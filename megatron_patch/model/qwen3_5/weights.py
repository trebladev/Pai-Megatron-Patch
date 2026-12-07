"""Load the text tensors of a dense Qwen3.5 HF checkpoint into a Megatron stage."""
import json
from pathlib import Path

import torch
from safetensors import safe_open


@torch.no_grad()
def load_text_weights(model, directory):
    directory = Path(directory)
    index = directory / 'model.safetensors.index.json'
    if index.exists():
        shards = json.loads(index.read_text())['weight_map']
    else:
        with safe_open(directory / 'model.safetensors', framework='pt') as f:
            shards = dict.fromkeys(f.keys(), 'model.safetensors')

    root = 'model.language_model.' if 'model.language_model.embed_tokens.weight' in shards else 'model.'
    tp = model.pg_collection.tp
    config = model.config

    def read(key):
        with safe_open(directory / shards[key], framework='pt') as f:
            return f.get_tensor(key)

    def shard(tensor, dim=0):
        if tensor.size(dim) % tp.size():
            raise ValueError(f'Cannot shard {tensor.shape} on dimension {dim} over TP={tp.size()}')
        return tensor.chunk(tp.size(), dim=dim)[tp.rank()]

    def copy(dest, src):
        if dest.shape != src.shape:
            raise ValueError(f'Checkpoint shape {src.shape} differs from model shape {dest.shape}')
        dest.copy_(src)

    embed = root + 'embed_tokens.weight'
    if model.pre_process:
        copy(model.embedding.word_embeddings.weight, shard(read(embed)))
    if model.post_process:
        copy(model.decoder.final_norm.weight, read(root + 'norm.weight'))
        if model.output_layer.weight is not None:
            copy(model.output_layer.weight, shard(read(embed if model.share_embeddings_and_output_weights
                                                       else 'lm_head.weight')))

    for layer in model.decoder.layers:
        index = layer.layer_number - 1
        prefix = f'{root}layers.{index // 2}.'

        def weight(key):
            return read(prefix + key + '.weight')

        kind = model.hybrid_override_pattern[index]
        if kind == '-':
            mlp = layer.mlp
            copy(layer.pre_mlp_layernorm.weight, weight('post_attention_layernorm'))
            copy(mlp.linear_fc1.weight, torch.cat([shard(weight('mlp.gate_proj')),
                                                   shard(weight('mlp.up_proj'))]))
            copy(mlp.linear_fc2.weight, shard(weight('mlp.down_proj'), 1))
        elif kind == '*':
            attn = layer.self_attention
            groups = config.num_query_groups
            heads = config.num_attention_heads // groups
            dim = config.kv_channels
            qg = weight('self_attn.q_proj').reshape(groups, heads, 2, dim, -1)
            rows = [qg.transpose(1, 2).reshape(groups, 2 * heads * dim, -1)]
            for key in ('k_proj', 'v_proj'):
                rows.append(weight('self_attn.' + key).reshape(groups, dim, -1))
            copy(attn.linear_qgkv.weight, shard(torch.cat(rows, dim=1)).flatten(0, 1))
            copy(attn.linear_qgkv.layer_norm_weight, weight('input_layernorm'))
            copy(attn.q_layernorm.weight, weight('self_attn.q_norm'))
            copy(attn.k_layernorm.weight, weight('self_attn.k_norm'))
            copy(attn.linear_proj.weight, shard(weight('self_attn.o_proj'), 1))
        else:
            m = layer.mixer
            sizes = [m.key_dim, m.key_dim, m.value_dim]
            q, k, v = weight('linear_attn.in_proj_qkv').split(sizes)
            rows = [weight('linear_attn.in_proj_z'), v, q, k,
                    weight('linear_attn.in_proj_b'), weight('linear_attn.in_proj_a')]
            copy(m.in_proj.weight, torch.cat([shard(row) for row in rows]))
            copy(m.in_proj.layer_norm_weight, weight('input_layernorm'))
            q, k, v = weight('linear_attn.conv1d').split(sizes)
            copy(m.conv1d.weight, torch.cat([shard(row) for row in (v, q, k)]))
            copy(m.norm.weight, weight('linear_attn.norm'))
            copy(m.out_proj.weight, shard(weight('linear_attn.out_proj'), 1))
            for key in ('A_log', 'dt_bias'):
                copy(getattr(m, key), shard(read(prefix + 'linear_attn.' + key)))
