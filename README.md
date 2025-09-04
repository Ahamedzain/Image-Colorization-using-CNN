# 🎨 Image Colorization using CNN

<p align="center">
  <img src="saved_eccv16.png" width="400" />
  <img src="saved_siggraph17.png" width="400" />
</p>

## 📖 Overview

This project is my implementation of automatic image colorization using Convolutional Neural Networks (CNNs). It builds upon groundbreaking research from:

- **ECCV16** model: "Colorful Image Colorization" by Richard Zhang, Phillip Isola, and Alexei A. Efros (ECCV 2016)
- **SIGGRAPH17** model: "Real-Time User-Guided Image Colorization with Learned Deep Priors" by Richard Zhang et al. (SIGGRAPH 2017)

My implementation preserves the core techniques while adding my own improvements and documentation to make the technology more accessible.

## ✨ Features

- 🖼️ Automatic colorization of grayscale images
- 🧠 Two different CNN models with unique colorization styles
- 🚀 Pre-trained models for instant use
- 📊 Side-by-side comparison visualization
- 💻 Simple command-line interface with expanded documentation

## 🚀 Getting Started

### Prerequisites

- Python 3.x
- Required packages (PyTorch, scikit-image, NumPy, Matplotlib, Pillow)

### Installation

```bash
# Clone the repository
git clone https://github.com/hashprasheeth/Image-Colorization-using-CNN.git
cd Image-Colorization-using-CNN

# Install dependencies
pip install -r requirements.txt
```

## 🔮 Usage

### Basic Usage

```bash
python demo_release.py -i imgs/ansel_adams3.jpg
```

This will:
1. Load the specified grayscale image
2. Colorize it using both models (ECCV16 and SIGGRAPH17)
3. Display the original, input, and both colorized versions
4. Save the results as `saved_eccv16.png` and `saved_siggraph17.png`

### Additional Options

```bash
# Specify a custom output filename prefix
python demo_release.py -i imgs/ansel_adams3.jpg -o my_colorized_image

# Use GPU acceleration (if available)
python demo_release.py -i imgs/ansel_adams3.jpg --use_gpu
```

## 💻 Code Example

You can also use the colorization models in your own Python code:

```python
import colorizers
import torch
from PIL import Image

# Load the models
colorizer_eccv16 = colorizers.eccv16(pretrained=True).eval()
colorizer_siggraph17 = colorizers.siggraph17(pretrained=True).eval()

# Load and preprocess your image
img = load_img('path/to/your/image.jpg')
(tens_l_orig, tens_l_rs) = preprocess_img(img, HW=(256,256))

# Colorize the image
out_img_eccv16 = postprocess_tens(tens_l_orig, colorizer_eccv16(tens_l_rs).cpu())
out_img_siggraph17 = postprocess_tens(tens_l_orig, colorizer_siggraph17(tens_l_rs).cpu())

# Save or display the results
plt.imsave('colorized_eccv16.png', out_img_eccv16)
plt.imsave('colorized_siggraph17.png', out_img_siggraph17)
```

## 🧠 How It Works

1. **Preprocessing**: Converts input RGB image to Lab color space and extracts the L channel
2. **Model Processing**: The L channel is processed through the CNN to predict a and b color channels
3. **Postprocessing**: The predicted a and b channels are combined with the original L channel and converted back to RGB

<p align="center">
  <img src="https://via.placeholder.com/800x300/ffffff/000000?text=Image+Colorization+Process" width="800" />
</p>

## 📚 Project Structure

```
Image-Colorization-using-CNN/
├── colorizers/             # Colorization models
│   ├── eccv16.py           # ECCV 2016 model implementation
│   ├── siggraph17.py       # SIGGRAPH 2017 model implementation
│   ├── base_color.py       # Base colorization class
│   └── util.py             # Utility functions
├── imgs/                   # Sample grayscale images
├── imgs_out/               # Example output images
├── demo_release.py         # Main demo script
└── requirements.txt        # Dependencies
```

## 📝 License

This project is based on academic research and uses model weights from the original implementations. The code modifications and documentation are licensed under the MIT License - see the LICENSE.md file for details.

## 📧 Contact

- **GitHub**: [@hashprasheeth](https://github.com/hashprasheeth)
- **Email**: prashethp1@gmail.com

## 🙏 Acknowledgements

- Original research papers: 
  - Zhang, R., Isola, P., & Efros, A. A. (2016). Colorful Image Colorization. In ECCV.
  - Zhang, R., Zhu, J. Y., Isola, P., Geng, X., Lin, A. S., Yu, T., & Efros, A. A. (2017). Real-Time User-Guided Image Colorization with Learned Deep Priors. ACM Transactions on Graphics (SIGGRAPH 2017).
- The PyTorch team for their excellent deep learning framework
- Berkeley AI Research (BAIR) laboratory
