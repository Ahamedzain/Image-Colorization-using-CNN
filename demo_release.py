#!/usr/bin/env python
# Enhanced Image Colorization Demo Script
# Author: Prasheeth P (@hashprasheeth)
# Email: prashethp1@gmail.com
# Based on the research from ECCV 2016 and SIGGRAPH 2017 papers on image colorization

import argparse
import matplotlib.pyplot as plt
import os
import time
import sys
from colorizers import *

def print_info(message):
    """Print info messages with formatting"""
    print(f"\033[94m[INFO]\033[0m {message}")

def print_success(message):
    """Print success messages with formatting"""
    print(f"\033[92m[SUCCESS]\033[0m {message}")

def print_error(message):
    """Print error messages with formatting"""
    print(f"\033[91m[ERROR]\033[0m {message}")

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Image Colorization using CNNs')
    parser.add_argument('-i', '--img_path', type=str, default='imgs/ansel_adams3.jpg',
                        help='Path to the input grayscale image')
    parser.add_argument('--use_gpu', action='store_true', 
                        help='Use GPU for faster processing if available')
    parser.add_argument('-o', '--save_prefix', type=str, default='saved', 
                        help='Output filename prefix (will save as {prefix}_eccv16.png and {prefix}_siggraph17.png)')
    parser.add_argument('-m', '--model', type=str, default='both', choices=['eccv16', 'siggraph17', 'both'],
                        help='Specify which model to use for colorization')
    parser.add_argument('-s', '--show', action='store_true', default=True,
                        help='Show the colorized images in a window')
    parser.add_argument('-ns', '--no-show', action='store_false', dest='show',
                        help='Do not show the colorized images in a window')
    parser.add_argument('-d', '--display_size', type=int, default=12,
                        help='Figure display size (width in inches)')
    
    opt = parser.parse_args()
    
    # Check if input file exists
    if not os.path.isfile(opt.img_path):
        print_error(f"Input file does not exist: {opt.img_path}")
        sys.exit(1)
        
    print_info(f"Processing image: {opt.img_path}")
    start_time = time.time()
    
    # Load colorization models based on user selection
    models_to_use = []
    if opt.model in ['eccv16', 'both']:
        print_info("Loading ECCV16 model...")
        colorizer_eccv16 = eccv16(pretrained=True).eval()
        if opt.use_gpu:
            print_info("Using GPU acceleration for ECCV16 model")
            colorizer_eccv16.cuda()
        models_to_use.append(('eccv16', colorizer_eccv16))
    
    if opt.model in ['siggraph17', 'both']:
        print_info("Loading SIGGRAPH17 model...")
        colorizer_siggraph17 = siggraph17(pretrained=True).eval()
        if opt.use_gpu:
            print_info("Using GPU acceleration for SIGGRAPH17 model")
            colorizer_siggraph17.cuda()
        models_to_use.append(('siggraph17', colorizer_siggraph17))
    
    # Load and preprocess the image
    print_info("Loading and preprocessing image...")
    img = load_img(opt.img_path)
    if img is None:
        print_error("Failed to load the image. Please check if it's a valid image file.")
        sys.exit(1)
    
    # Preprocess the image
    (tens_l_orig, tens_l_rs) = preprocess_img(img, HW=(256, 256))
    if opt.use_gpu:
        tens_l_rs = tens_l_rs.cuda()
    
    # Create the grayscale version for comparison
    img_bw = postprocess_tens(tens_l_orig, torch.cat((0*tens_l_orig, 0*tens_l_orig), dim=1))
    
    # Process with selected models
    results = {}
    for model_name, model in models_to_use:
        print_info(f"Colorizing with {model_name} model...")
        output = postprocess_tens(tens_l_orig, model(tens_l_rs).cpu())
        results[model_name] = output
        
        # Save the output
        output_filename = f"{opt.save_prefix}_{model_name}.png"
        plt.imsave(output_filename, output)
        print_success(f"Saved colorized image as {output_filename}")
    
    # Show comparison if requested
    if opt.show:
        fig_size = (opt.display_size, opt.display_size * 2/3)
        plt.figure(figsize=fig_size)
        
        # Determine subplot layout based on number of models
        num_models = len(models_to_use)
        total_plots = num_models + 2  # original + grayscale + models
        
        # Original image
        plt.subplot(2, (total_plots+1)//2, 1)
        plt.imshow(img)
        plt.title('Original')
        plt.axis('off')
        
        # Grayscale image
        plt.subplot(2, (total_plots+1)//2, 2)
        plt.imshow(img_bw)
        plt.title('Grayscale Input')
        plt.axis('off')
        
        # Model outputs
        plot_idx = 3
        for model_name, _ in models_to_use:
            plt.subplot(2, (total_plots+1)//2, plot_idx)
            plt.imshow(results[model_name])
            plt.title(f'Output ({model_name.upper()})')
            plt.axis('off')
            plot_idx += 1
            
        elapsed = time.time() - start_time
        plt.suptitle(f'Image Colorization Results (processed in {elapsed:.2f}s)', fontsize=16)
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        print_info("Displaying results...")
        plt.show()
    
    print_success(f"Processing complete! Total time: {time.time() - start_time:.2f}s")

if __name__ == '__main__':
    main()
