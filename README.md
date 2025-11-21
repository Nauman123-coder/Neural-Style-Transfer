# Deep Learning & Art: Neural Style Transfer

![Neural Style Transfer Result](images/louvre_generated.png)

## Overview

This project implements Neural Style Transfer (NST), an algorithm created by Gatys et al. (2015) that merges two images to create artistic visualizations. The algorithm combines the **content** of one image with the **style** of another to generate a unique artistic output. In this implementation, we blend the Louvre museum in Paris (content image) with Claude Monet's impressionist painting style (style image) to create stunning artistic renditions.

## Real-World Applications

Neural Style Transfer has found diverse applications in:

- **Digital Art Creation**: Artists use NST to create unique artwork by combining different artistic styles
- **Photo Enhancement Apps**: Mobile applications like Prisma and DeepArt use NST to transform photos into artistic images
- **Video Game Design**: Game developers apply NST for creating artistic visual effects and environments
- **Fashion and Design**: Textile and fashion designers use NST to generate new patterns and designs
- **Film and Animation**: Visual effects studios employ NST for stylizing scenes and creating unique visual aesthetics

## Dataset

The project uses the following images:

- **Content Image**: Louvre Museum pyramid (louvre_small.jpg) - 400x400 pixels
- **Style Image**: Claude Monet's impressionist painting (monet.jpg) - 400x400 pixels
- Images are preprocessed and normalized before being fed into the model

## Model Architecture

### Pre-trained VGG19 Network

The implementation uses **VGG-19**, a 19-layer convolutional neural network pre-trained on ImageNet database. Transfer learning is applied by utilizing the learned features from VGG-19 without training from scratch.

**Model Configuration:**
- Input shape: (400, 400, 3)
- Pre-trained weights: ImageNet
- Trainable: False (frozen layers)

### Layer Selection

**Content Representation:**
- Layer: `block5_conv4`
- Captures high-level content features

**Style Representation:**
- `block1_conv1` (weight: 0.2)
- `block2_conv1` (weight: 0.2)
- `block3_conv1` (weight: 0.2)
- `block4_conv1` (weight: 0.2)
- `block5_conv1` (weight: 0.2)

Multiple layers capture style at different scales, from simple textures to complex patterns.

## Cost Functions

### Content Cost Function

Measures the difference between content image activations and generated image activations:

```
J_content(C,G) = (1 / (4 × n_H × n_W × n_C)) × Σ(a_C - a_G)²
```

### Style Cost Function

Uses Gram matrices to capture style correlations between feature maps:

```
J_style(S,G) = Σ λ[l] × J_style[l](S,G)
```

Where the style cost for each layer is computed as:

```
J_style[l] = (1 / (4 × n_C² × (n_H × n_W)²)) × Σ(G_gram_S - G_gram_G)²
```

### Total Cost Function

Combines content and style costs with hyperparameters α and β:

```
J(G) = α × J_content(C,G) + β × J_style(S,G)
```

**Default hyperparameters:**
- α (content weight) = 10
- β (style weight) = 40

## Training Process

1. **Initialization**: Generated image is initialized with content image plus random noise
2. **Optimizer**: Adam optimizer with learning rate = 0.01
3. **Epochs**: 2501 iterations (can be increased for better results)
4. **Update Method**: Gradient descent on pixel values using TensorFlow's GradientTape
5. **Image Clipping**: Pixel values clipped between 0 and 1 after each update

## Results

The algorithm successfully generates artistic images that preserve the content structure while adopting the artistic style. Example outputs include:

- Louvre Museum with Monet's impressionist style
- Ancient Persepolis with Van Gogh's Starry Night style
- Cyrus the Great's tomb with Persian ceramic style
- Scientific fluid visualization with abstract painting style

## Key Features

- **Transfer Learning**: Leverages pre-trained VGG-19 model
- **Multi-layer Style Extraction**: Captures style at multiple scales
- **Customizable Weights**: Adjustable α and β parameters for content-style balance
- **Flexible Architecture**: Can use custom content and style images

## Requirements

- TensorFlow
- NumPy
- PIL (Python Imaging Library)
- Matplotlib
- SciPy

## Usage

1. Load content and style images
2. Initialize generated image
3. Load pre-trained VGG-19 model
4. Run optimization for desired epochs
5. Save generated artistic image

The implementation allows customization of hyperparameters, layer selections, and training duration to achieve desired artistic effects.
