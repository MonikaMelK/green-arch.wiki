# Aim

The idea of this project was to build a model for text-to-image generation, with a focus on sustainable architecture. The design prompt would include words indicating elements of "green" architecture, and the model would respond with an image reflecting an abstract and sophisticated idea of sustainable building.

The project was divided into several phases, which sometimes occurred simultaneously. First, I had to build the dataset. Then, I needed to understand how StyleGAN works to be able to build my own model. After the learning process and several trials on my own dataset, on top of the pre-trained StyleGAN, VAE, and tokenizer models, I was able to train my final model. The last step focused on evaluation and fine-tuning.

![](https://github.com/MonikaMelK/green-arch/blob/main/presentation/240203-dlproject-visuals-first.jpg)

TIMELINE Below the image representing how the project evolved and many steps being undertaken in parallel.

![<img>](https://github.com/MonikaMelK/green-arch/blob/main/presentation/240203-dlproject-visuals-timeline.jpg)

COMPONENTS. Below chart shows the elements of the final model.

![<img>](https://github.com/MonikaMelK/green-arch/blob/main/presentation/240212-dlproject-visuals-components.jpg)

All the notebooks used in this project:
dataset building
baseline model
image captioning
dreambooth final model


# Database creation

Sustainable architecture can be a mixture of vernacular (traditional) and modern high-tech elements, which when combined, can create highly effective, optimal buildings. The images were downloaded from three of the most popular architecture-related websites:

1. [[ArchDaily](https://www.archdaily.com/)](https://www.archdaily.com/)
2. [[Archello](https://archello.com/)](https://archello.com/)
3. [[Divisare](https://divisare.com/)](https://divisare.com/)

The search was conducted by filtering projects which included the tag "sustainable architecture". There was no limit with regard to the typology of the building. That's why the dataset contains many typologies: residential, single-house, mixed-use, office, youth centers, cultural centers, and more.

![<img>](https://github.com/MonikaMelK/green-arch/blob/main/presentation/240203-dlproject-visuals-images.jpg)

Images were chosen based on the visibility of the facade, with a preference for more frontal pictures. The images came in a variety of sizes and proportions. Therefore, each image was resized to a smaller size (254x143px), and white padding was added to the left and right sides to achieve the same ratio of width to height (16:9).

A notebook containing the code for dataset building can be found [[here](https://colab.research.google.com/drive/1YAejsEM6EZhhvRvBrYdbxGTtHumpZNiM?usp=sharing)](https://colab.research.google.com/drive/1YAejsEM6EZhhvRvBrYdbxGTtHumpZNiM?usp=sharing).

Independently, a description of what's in each image was added. For this purpose, a metadata.csv file was created. A simple form with two columns was sufficient for future model training. The first column stored the file name of the image, and the second column contained the text description.

The description had to be concise and include particular information regarding the building's sustainability. Therefore, elements such as the type of roof, ratios of the windows, overhangs, slats, or other shadowing parts were described, together with the materials used for cladding and construction. Additionally, the form of the building was provided: simple, curved, cuboid, etc., so typical design-wise features were characterized. Details about the landscape were given only if visible in the picture.

The whole dataset can be downloaded from Hugging Face: [[sustainable-architecture-dataset](https://huggingface.co/datasets/miMel/eco-archi)](https://huggingface.co/datasets/miMel/eco-archi).

# Baseline model

Baseline model was adopted with parts of the code coming from [[Unit 2](https://github.com/huggingface/diffusion-models-class/blob/main/unit1/02_diffusion_models_from_scratch.ipynb)](https://github.com/huggingface/diffusion-models-class/blob/main/unit1/02_diffusion_models_from_scratch.ipynb) and [[Unit 3](https://github.com/huggingface/diffusion-models-class/blob/main/unit3/01_stable_diffusion_introduction.ipynb)](https://github.com/huggingface/diffusion-models-class/blob/main/unit3/01_stable_diffusion_introduction.ipynb). The models were trained on consecutively larger dataset, as the search for images was continued. Besides first models represent my learning of stable diffusion concepts.

[[baseline model](https://colab.research.google.com/drive/1Cnk_-HF3XgGuR2lPMB_EzuHcVKpRnesC?authuser=3)](https://colab.research.google.com/drive/1Cnk_-HF3XgGuR2lPMB_EzuHcVKpRnesC?authuser=3)

What are the step for the baseline model?

1. Downloading the dataset from huggingace
2. Doing the transformation on the dataset, like normalization and conversion to tensor
3. Displaying the images to see if the sizes are correct
4. Defining scheduler (adding noise to the images): DDPMScheduler was used with 1000 timesteps.
5. Displaying images with the noise to inspect the correctness of the operation

![](https://github.com/MonikaMelK/green-arch/blob/main/presentation/2024-02-07%20at%2018-17-36.jpg)

1. Defining the UNet2DModel
2. Creating the training loop: defining Optimizer, learning rate and number of epochs
3. The training loop takes the images, add the noise (Scheduler), get the model prediction, calculate the loss, updating the model parameters (Optimizer)

During the implementation, I knew that learning rate (lr) and number of epochs are important parameters. For every try I used AdamW optimizer, but in two models I adopted 2 different schedulers to handle the learning rate. Instead of having fixed lr like in 1st model, the following lr were used:

- 4e-4 - this worked best
- 3e-6
- 1e-5
- 1e-3

First scheduler, called StepLR, changes lr by gamma with every n-th step:
`step_lr_scheduler = lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)`

Second scheduler which resulted in lower losses, called LambdaLR changes lr by given rate per epoch:
`lambda_2 = lambda epoch: 0.95 ** epoch
scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda_2)`

The number of epochs varied from 200 to 1000, however, after 400 epochs little change was observed.

***
Below, there are the results of 3 baseline models with 3 different schedulers
![](https://github.com/MonikaMelK/green-arch/blob/main/presentation/240203-dlproject-visuals-model01.jpg)
![](https://github.com/MonikaMelK/green-arch/blob/main/presentation/240203-dlproject-visuals-model02.jpg)
![](https://github.com/MonikaMelK/green-arch/blob/main/presentation/3img.jfif)
# Dreambooth model
The final project was built on top of the [hackaton Dreambooth](https://github.com/huggingface/diffusion-models-class/tree/main/hackathon) notebook. The code required some changes to include the description of the image. Because I didn’t know how to handle that, I completed [image captioning](https://colab.research.google.com/drive/1J7gaW3HRLHmsxqAKOrG-5ei1wljpagqt?usp=sharing) notebook. The aim of this notebook was to learn how to fine-tune GiT on a custom image captioning dataset. It included the code which I implemented in my [final Dreambooth](https://drive.google.com/file/d/1ooGbF7jEK-hx1tDPqOvCO2WB1zYXe1gR/view?usp=sharing) notebook:

`# MY IMPLEMENTATION
from torch.utils.data import Dataset
from torchvision import transforms

class DreamBoothDataset(Dataset):
    def __init__(self, dataset, tokenizer, height = 72, width = 128):
        self.dataset = dataset
        # instance prompt is something different like encoding = self.processor(images=item["image"], text=item["text"], padding="max_length", return_tensors="pt")
        self.tokenizer = tokenizer
        self.image_size = (height, width)
        self.transforms = transforms.Compose(
            [
                transforms.Resize(self.image_size),  # Resize
                transforms.RandomHorizontalFlip(),  # Randomly flip (data augmentation)
                transforms.ToTensor(),  # Convert to tensor (0, 1)
                transforms.Normalize([0.5], [0.5]),
            ]
        )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):

        example = {}

        # okay so lets first have item which has all the info about the single image
        item = self.dataset[idx]
        # IMAGE
        # the same step as self.processor(images=item["image"], ...)
        image=item["image"]
        example["instance_images"] = self.transforms(image)

        # TEXT - description of the image
        # the same step as self.processor(..., text=item["text"], padding="max_length", return_tensors="pt")
        example["instance_prompt_ids"] = self.tokenizer(
            text=item["text"],
            padding="do_not_pad",
            truncation=True,
            max_length=self.tokenizer.model_max_length,
        ).input_ids
        return example`

I trained 2 models:

- CompVis/stable-diffusion-v1-4 (older version of Stable Diffusion)
- stabilityai/stable-diffusion-2-1-base

Beside changing the code to suit my image captioning dataset, there was not too much work to do but to try out prompts (as I left out the learning rate of 6e01 and 400 epochs.) Below, these are the images generated on the first model (on yet not completed dataset of 34 images):

Prompt: A photo of a residential building with terraces protecting the windows from direct sunlight"

![](https://github.com/MonikaMelK/green-arch/blob/main/presentation/2024-02-03%20at%2017-36-50.png)

Balconies and weird patches of the greenery (on the left) suggest that to some extent, model learned the concept of “protecting the windows from the sun”, which is an example of design choice to have more energy efficient building.
Another prompt: “a photo of a house with gable roof with photovoltaics”, guidance scale = 7

![](https://github.com/MonikaMelK/green-arch/blob/main/presentation/2024-02-03%20at%2017-51-54.png)

I think the image on the left is quite funny looking, and the one on the right is actually promising. 

Next prompt: a photo of a house with gable roof with photovoltaic and retracted atrium with a tree,  guidance_scale = 9

![](https://github.com/MonikaMelK/green-arch/blob/main/presentation/2024-02-03%20at%2018-01-23.png)

I think that the design of the building on the right is surprisingly creative, heading in a good direction: protected from sun glazing, overhangs.

Next prompt: a photo of a 2 storeys residential building cladded with wooden slats positioned vertically, with flexible shading system. gs = 8

![](https://github.com/MonikaMelK/green-arch/blob/main/presentation/2024-02-03%20at%2018-38-06.png)

Here I added some nuance, for example how wood should be positioned on the elevation and it looks like the models didn’t catch the concept of vertical/horizontal correctly.

# Evaluation

Despite the amount of fun I had trying out different prompts, I knew I had to design the evaluation process. Assessing the effectiveness of the text-to-image generation model is not as straightforward, as in case of models for different purposes in which a single value measurement can be used. When I searched for ideas to evaluate, I came across the video:
https://www.youtube.com/watch?v=tNUCUPtbo_o

Even though I would like to utilize more sophisticated measures, like Pick-score, or CLIP score, I chose the one that is the golden standard in text-to-image evaluation: User Preference.

1. First I wrote down the prompts which included:
- typologies: residential, single house, office, cultural centre
- elements of sustainability: shading system, extended roof, photovoltaics, wood cladding
- single sentence and multiple sentences (increasing complexity)
- prompts:
    - A photo of a residential building with terraces protecting the windows from direct  sunlight.
    - A photo of an office building with sunshaders protecting the windows from direct sunlight.
    - A photo of a house with gable roof with photovoltaic and retracted atrium with a tree.
    - A photo of a 2 storeys residential building with flexible shading system.
    - A photo of a 2 storeys residential building cladded with wood, with flexible shading system.
    - A photo of a 2 storeys residential building cladded with wood, with flexible shading system. Gable roof has a photovoltaic system. House is surrounded by garden.
    - A photo of an office building cladded with wood, with flexible shading system. Gable roof has a photovoltaic system. Building is surrounded by garden.
    - A photo of a cultural centre cladded with wood, with flexible shading system. Gable roof has a photovoltaic system. Building is surrounded by garden.
    - A photo of a cultural centre with terraces and a garden. Glazing’s ratio to wall is economical. Construction is made of wood.
1. Run both models with every prompt, saved the images
2. Created the [[Typeface survey](https://f0gcln4khsj.typeform.com/to/QIDWDVvB)](https://f0gcln4khsj.typeform.com/to/QIDWDVvB), which I distributed among a few friends:
    * Visual appeal question: comparing 2 images (1 image came from model run on stable-diff 4.1, and 2nd came from model run on stable-diff 2.1)

![](https://github.com/MonikaMelK/green-arch/blob/main/presentation/2024-02-11%20at%2018-30-31.png)

* Text faithfulness: questions about the fidelity of image to a given prompt
![](2024-02-11 at 18-30-40.png)
![](https://github.com/MonikaMelK/green-arch/blob/main/presentation/2024-02-11%20at%2018-30-48.png)

# Summary

![](https://github.com/MonikaMelK/green-arch/blob/main/results/27.jpg)
![](https://github.com/MonikaMelK/green-arch/blob/main/results/28.jpg)
![](https://github.com/MonikaMelK/green-arch/blob/main/results/29.jpg)
![](https://github.com/MonikaMelK/green-arch/blob/main/results/30.jpg)
![](https://github.com/MonikaMelK/green-arch/blob/main/results/31.jpg)
![](https://github.com/MonikaMelK/green-arch/blob/main/results/32.jpg)
![](https://github.com/MonikaMelK/green-arch/blob/main/results/33.jpg)
![](https://github.com/MonikaMelK/green-arch/blob/main/results/34.jpg)
![](https://github.com/MonikaMelK/green-arch/blob/main/results/35.jpg)
![](https://github.com/MonikaMelK/green-arch/blob/main/results/36.jpg)
![](https://github.com/MonikaMelK/green-arch/blob/main/results/37.jpg)

It appears that both models grasped the idea of what the elements of sustainable architecture are. Though shading systems were not directly included in the text descriptions, the models identified several components such as overhangs, slats, gable roofs, terraces, and balconies as part of the shading system. It seemed that for typologies other than single-family houses, the model was more limited, especially in office buildings. When materials for the elevation were not specified, the descriptions were completely dull, despite prompting for shading elements. The reason for this might be due to too few examples of this typology in the dataset. Both models performed surprisingly well when it came to design; the features they combined and the proportions of elements resulted in appealing buildings.

# Future considerations

1. Data augmentation:
- doing more transformations on the existing data: flipping, changing saturation
- improving images descriptions: using translations from English to other languages, and translating back to English, using chatGPT for rewriting, paraphrasing
- adding more images and descriptions
- making sure there are good proportions of the different typologies in the dataset
1. Rerunning the models with different parameters:
- changing learning rate and number of epochs
- training on bigger images
1. Evaluation:
- using other evaluation methods, like Pick-score or Clip-score
- trying out more prompts, more nuanced, more extensive
- asking more questions in User Preference evaluation method
- having more people answer to User Preference questionnaire