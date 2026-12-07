"""Full text stack forward, backward and SGD update on one CUDA GPU."""
import argparse
import sys
from pathlib import Path

import torch
from megatron.core import parallel_state, tensor_parallel
from megatron.training.arguments import parse_args, validate_args
from megatron_patch.arguments import get_patch_args
from megatron_patch.model.qwen3_next.model_provider import mamba_builder
from config_args import model_args


def main(path, weights, reference):
    sys.argv[1:] = model_args(path) + [
        '--micro-batch-size', '1', '--seq-length', '32', '--bf16',
        '--no-gradient-accumulation-fusion', '--no-rope-fusion', '--no-masked-softmax-fusion',
        '--attention-backend', 'unfused',
    ]
    args = validate_args(parse_args(extra_args_provider=get_patch_args))
    args.qwen35_config = path
    torch.cuda.set_device(0)
    torch.distributed.init_process_group('nccl')
    parallel_state.initialize_model_parallel()
    tensor_parallel.model_parallel_cuda_manual_seed(1234)
    model = mamba_builder(args, True, True).to(device='cuda', dtype=torch.bfloat16)
    if weights:
        from megatron_patch.model.qwen3_5.weights import load_text_weights
        load_text_weights(model, weights)
    tokens = torch.arange(1000, 1001 + args.seq_length, device='cuda').unsqueeze(0)
    positions = torch.arange(args.seq_length, device='cuda').unsqueeze(0)
    if reference:
        with torch.no_grad():
            logits = model(tokens[:, :-1], positions, None)[0, -1].float().cpu()
        expected = torch.load(reference, weights_only=True)
        cosine = torch.nn.functional.cosine_similarity(logits, expected, dim=0).item()
        rmse = (logits - expected).square().mean().sqrt().item()
        print(f'HF last-token logits: cosine={cosine:.7f} RMSE={rmse:.5f}', flush=True)
        assert cosine > 0.999 and rmse < 0.15
    loss = model(tokens[:, :-1], positions, None, labels=tokens[:, 1:].contiguous()).float().mean()
    loss.backward()
    for name, param in model.named_parameters():
        if param.grad is None or not param.grad.isfinite().all():
            raise RuntimeError(f'Missing or nonfinite gradient for {name}')
    weight = model.decoder.layers[0].mixer.out_proj.weight
    before = weight.detach().clone()
    torch.optim.SGD(model.parameters(), lr=0.01, foreach=False).step()
    assert torch.isfinite(loss) and (before != weight).any()
    print(f'{path}: parameters={sum(p.numel() for p in model.parameters())} '
          f'loss={loss.item():.6f} peak_GiB={torch.cuda.max_memory_allocated()/2**30:.2f}')
    torch.distributed.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('config', type=Path)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--reference', type=Path)
    options = parser.parse_args()
    main(options.config, options.weights, options.reference)
