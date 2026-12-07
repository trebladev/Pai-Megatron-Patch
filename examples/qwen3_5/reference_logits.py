"""Generate the Transformers reference consumed by smoke_test.py --reference."""
import argparse

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText


@torch.inference_mode()
def main(directory, output):
    config = AutoConfig.from_pretrained(directory)
    factory = AutoModelForImageTextToText if hasattr(config, 'vision_config') else AutoModelForCausalLM
    model = factory.from_pretrained(directory, dtype=torch.bfloat16, device_map='cuda',
                                    attn_implementation='eager').eval()
    tokens = torch.arange(1000, 1032, device='cuda').unsqueeze(0)
    logits = model(input_ids=tokens, use_cache=False, logits_to_keep=1).logits
    torch.save(logits[0, -1].float().cpu(), output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory')
    parser.add_argument('output')
    args = parser.parse_args()
    main(args.directory, args.output)
