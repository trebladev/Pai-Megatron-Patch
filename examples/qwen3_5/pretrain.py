"""Dense Qwen3.5 language-model pretraining."""
import argparse
import sys
from functools import partial
from pathlib import Path

from config_args import model_args
from model_provider import model_provider
from megatron.core.enums import ModelType
from megatron.training import pretrain
from megatron_patch.arguments import get_patch_args
from megatron_patch.data import train_valid_test_datasets_provider
from megatron_patch.model.qwen3_next.model_provider import mamba_builder
from megatron_patch.template.helper import forward_step


def extra_args(parser, config_path):
    parser = get_patch_args(parser)
    parser.set_defaults(patch_tokenizer_type='Qwen3_5Tokenizer',
                        tokenizer_model=str(config_path if config_path.is_dir() else config_path.parent))
    parser.add_argument('--qwen35-config', required=True)
    parser.add_argument('--qwen35-hf-weights', help='Initialize from HF safetensors on a fresh run')
    return parser


def builder(args, pre_process, post_process, vp_stage=None):
    model = mamba_builder(args, pre_process, post_process, vp_stage)
    if args.qwen35_hf_weights:
        from megatron_patch.model.qwen3_5.weights import load_text_weights
        load_text_weights(model, args.qwen35_hf_weights)
    return model


if __name__ == '__main__':
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument('--qwen35-config', required=True)
    options, _ = config_parser.parse_known_args()
    sys.argv.extend(model_args(options.qwen35_config))
    train_valid_test_datasets_provider.is_distributed = True
    pretrain(train_valid_test_datasets_provider, partial(model_provider, builder),
             ModelType.encoder_or_decoder, forward_step, extra_args_provider=partial(extra_args, config_path=Path(options.qwen35_config)))
