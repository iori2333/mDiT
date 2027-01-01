# Qwen-Image 2.1

The default is stage partitioning. The following local files are required.
No model weights are included.

- `text_encoders/qwen3vl_8b_int8_convrot.safetensors`
- `diffusion_models/qwen_image_2.1_int8_convrot.safetensors`
- `vae/qwen_image_2.1_vae_bf16.safetensors`

Use [the generation example](../../examples/qwen_image21_t2i_request.example.json)
or [the edit example](../../examples/qwen_image21_i2i_request.example.json).
Sizes are multiples of 16, from 256 through 4096 per dimension. An edit takes
1–16 ordered images. On the server, use an uploaded data URI or
`output:filename.png`. CLI requests may use local paths. The first image is
the base for the optional mask. White pixels are editable and black pixels
preserve the resized base. Uploaded inputs can be included in image metadata.

Standard adapters go in `models.loras` as objects with `path` and
`strength`. For the [Fun-Acc 4-step export](https://huggingface.co/alibaba-pai/Qwen-Image-2.1-Fun-Acc-LoRAs)
use only that adapter at strength 1 and set `params.steps` to 4. Its fixed
[configuration](https://huggingface.co/alibaba-pai/Qwen-Image-2.1-Fun-Acc-LoRAs/blob/main/models/pdd_config.json)
specifies four output heads, full norm replacements and the Euler schedule.

Use a 32-bit seed for compatibility with earlier local experiments.
Larger seeds initialize MT19937 with both words. Identical seeds do not
guarantee identical results across architectures or C++ standard libraries.
