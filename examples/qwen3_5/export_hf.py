"""Export a torch_dist iteration directory as a dense text-only HF checkpoint."""
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file

from megatron.core import dist_checkpointing, parallel_state, tensor_parallel
from megatron.training.arguments import parse_args, validate_args
from megatron_patch.arguments import get_patch_args
from megatron_patch.model.qwen3_next.model_provider import mamba_builder
from config_args import model_args


def text_weights(model):
    yield {'model.embed_tokens.weight': model.embedding.word_embeddings.weight}
    yield {'model.norm.weight': model.decoder.final_norm.weight}
    if not model.share_embeddings_and_output_weights:
        yield {'lm_head.weight': model.output_layer.weight}

    c = model.config
    for i, layer in enumerate(model.decoder.layers):
        prefix = f'model.layers.{i // 2}.'
        kind = model.hybrid_override_pattern[i]
        if kind == '-':
            gate, up = layer.mlp.linear_fc1.weight.chunk(2)
            tensors = {
                'post_attention_layernorm.weight': layer.pre_mlp_layernorm.weight,
                'mlp.gate_proj.weight': gate, 'mlp.up_proj.weight': up,
                'mlp.down_proj.weight': layer.mlp.linear_fc2.weight,
            }
        elif kind == '*':
            a = layer.self_attention
            groups, dim = c.num_query_groups, c.kv_channels
            heads = c.num_attention_heads // groups
            qg, k, v = a.linear_qgkv.weight.view(groups, -1, c.hidden_size).split(
                [2 * heads * dim, dim, dim], dim=1)
            qg = qg.reshape(groups, 2, heads, dim, -1).transpose(1, 2)
            tensors = {
                'input_layernorm.weight': a.linear_qgkv.layer_norm_weight,
                'self_attn.q_proj.weight': qg.reshape(-1, c.hidden_size),
                'self_attn.k_proj.weight': k.reshape(-1, c.hidden_size),
                'self_attn.v_proj.weight': v.reshape(-1, c.hidden_size),
                'self_attn.q_norm.weight': a.q_layernorm.weight,
                'self_attn.k_norm.weight': a.k_layernorm.weight,
                'self_attn.o_proj.weight': a.linear_proj.weight,
            }
        else:
            m = layer.mixer
            nk, nv, h = m.key_dim, m.value_dim, m.num_v_heads
            z, v, q, k, b, a = m.in_proj.weight.split([nv, nv, nk, nk, h, h])
            cv, cq, ck = m.conv1d.weight.split([nv, nk, nk])
            tensors = {
                'input_layernorm.weight': m.in_proj.layer_norm_weight,
                'linear_attn.in_proj_qkv.weight': torch.cat([q, k, v]),
                'linear_attn.in_proj_z.weight': z, 'linear_attn.in_proj_a.weight': a,
                'linear_attn.in_proj_b.weight': b, 'linear_attn.conv1d.weight': torch.cat([cq, ck, cv]),
                'linear_attn.A_log': m.A_log, 'linear_attn.dt_bias': m.dt_bias,
                'linear_attn.norm.weight': m.norm.weight, 'linear_attn.out_proj.weight': m.out_proj.weight,
            }
        yield {prefix + key: value for key, value in tensors.items()}


@torch.no_grad()
def export(options):
    if options.output.exists():
        raise FileExistsError(options.output)
    sys.argv[1:] = model_args(options.config) + ['--micro-batch-size', '1', '--seq-length', '32', '--bf16', '--no-gradient-accumulation-fusion', '--attention-backend', 'unfused']
    args = validate_args(parse_args(extra_args_provider=get_patch_args))
    args.qwen35_config = options.config
    torch.distributed.init_process_group('nccl')
    if torch.distributed.get_world_size() != 1:
        raise ValueError('Run export with one GPU')
    parallel_state.initialize_model_parallel()
    tensor_parallel.model_parallel_cuda_manual_seed(1234)
    model = mamba_builder(args, True, True).to(device='cuda', dtype=torch.bfloat16)
    state = dist_checkpointing.load({'model': model.sharded_state_dict()}, str(options.iteration))
    model.load_state_dict(state['model'])
    del state

    source = options.config if options.config.is_file() else options.config / 'config.json'
    config = json.loads(source.read_text())
    text = config.get('text_config', config).copy()
    text.update(architectures=['Qwen3_5ForCausalLM'], tie_word_embeddings=model.share_embeddings_and_output_weights)
    options.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=options.output.parent) as tmp:
        directory = Path(tmp) / 'checkpoint'
        directory.mkdir()
        index = {}
        total_size = 0
        for i, tensors in enumerate(text_weights(model)):
            shard = f'model-{i:05d}.safetensors'
            save_file({k: t.cpu().contiguous() for k, t in tensors.items()}, directory / shard)
            total_size += sum(t.numel() * t.element_size() for t in tensors.values())
            index.update(dict.fromkeys(tensors, shard))
        (directory / 'model.safetensors.index.json').write_text(json.dumps(
            {'metadata': {'total_size': total_size}, 'weight_map': index}, indent=2))
        (directory / 'config.json').write_text(json.dumps(text, indent=2))
        for name in ('tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt',
                     'special_tokens_map.json', 'chat_template.jinja'):
            if (source.parent / name).is_file():
                shutil.copy(source.parent / name, directory / name)
        directory.rename(options.output)
    torch.distributed.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('iteration', type=Path)
    parser.add_argument('output', type=Path)
    export(parser.parse_args())
