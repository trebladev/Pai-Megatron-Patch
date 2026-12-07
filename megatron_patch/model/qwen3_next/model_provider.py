from megatron.core.models.mamba import MambaModel
from megatron.training import print_rank_0
from megatron.training.arguments import core_transformer_config_from_args

from megatron_patch.model.qwen3_next.layer_specs import get_qwen3_next_layer_spec
from megatron_patch.model.qwen3_next.transformer_config import Qwen3NextTransformerConfig


def mamba_builder(args, pre_process, post_process, vp_stage=None, config=None):
    print_rank_0('building MAMBA model ...')
    if config is None:
        config = core_transformer_config_from_args(args, Qwen3NextTransformerConfig)
    if getattr(args, 'qwen35_config', None):
        if args.context_parallel_size != 1:
            raise ValueError("Qwen3.5 Gated DeltaNet requires context parallel size 1")
        if args.reset_position_ids or args.reset_attention_mask:
            raise ValueError("Qwen3.5 Gated DeltaNet requires continuous positions within each sample")
        if any(heads % args.tensor_model_parallel_size for heads in (
            config.mamba_num_groups, config.mamba_num_heads, config.num_query_groups
        )):
            raise ValueError("Tensor parallel size must divide the GDN and attention head groups")
        config.head_k_dim = config.mamba_state_dim
        config.head_v_dim = config.mamba_head_dim
        config.num_k_heads = config.mamba_num_groups
        config.num_v_heads = config.mamba_num_heads
    assert args.use_legacy_models is False, "Mamba only supported in Mcore!"

    model = MambaModel(
        config=config,
        mamba_stack_spec=get_qwen3_next_layer_spec(args),
        vocab_size=args.padded_vocab_size,
        max_sequence_length=args.max_position_embeddings,
        pre_process=pre_process,
        hybrid_attention_ratio=args.hybrid_attention_ratio,
        hybrid_mlp_ratio=args.hybrid_mlp_ratio,
        hybrid_override_pattern=args.hybrid_override_pattern,
        post_process=post_process,
        fp16_lm_cross_entropy=args.fp16_lm_cross_entropy,
        parallel_output=True,
        share_embeddings_and_output_weights=not args.untie_embeddings_and_output_weights,
        position_embedding_type=args.position_embedding_type,
        rotary_percent=args.rotary_percent,
        rotary_base=args.rotary_base,
    )

    return model
