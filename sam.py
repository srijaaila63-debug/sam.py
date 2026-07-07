import torch
from diffusers import StableDiffusionPipeline
import matplotlib.pyplot as plt

model_id = "runwayml/stable-diffusion-v1-5"

pipe = StableDiffusionPipeline.from_pretrained(
    model_id
).to("cuda")

prompts = ["A city surrounded with beatutiful gardens",
         " A chlid boy with god",
         "both lovers are in the garden"
]
for prompt in (prompts):
  result=pipe(prompt).images[0]

plt.figure(figsize=(8, 6))
plt.axis("off")
plt.imshow(result)
plt.show()
