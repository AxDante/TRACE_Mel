#!/usr/bin/env python3

import numpy as np
from scipy.ndimage import label
from skimage.measure import regionprops

def detect_box(bipartition, seed, dims, scales=None, initial_im_size=None):
    """
    Detect bounding box and connected components from components.segmentation.
    
    Args:
        bipartition: Binary segmentation mask
        seed: Seed point index
        dims: Dimensions of the segmentation
        scales: Scale factors (default: [16, 16])
        initial_im_size: Initial image size
    
    Returns:
        tuple: (bbox, area, centroid, connected_components)
    """
    if scales is None:
        scales = [16, 16]
    
    # Convert seed index to 2D coordinates
    seed_y, seed_x = np.unravel_index(seed, dims)
    
    # Find connected components
    labeled_mask, num_labels = label(bipartition)
    
    # Find the component containing the seed point
    seed_label = labeled_mask[seed_y, seed_x]
    
    if seed_label == 0:
        # If seed is in background, find nearest foreground component
        foreground_mask = bipartition > 0
        if np.any(foreground_mask):
            # Find the largest connected component
            props = regionprops(labeled_mask)
            if props:
                largest_component = max(props, key=lambda x: x.area)
                seed_label = largest_component.label
    
    # Extract the component containing the seed
    component_mask = (labeled_mask == seed_label)
    
    if not np.any(component_mask):
        # Fallback: use the entire foreground
        component_mask = bipartition > 0
    
    # Get coordinates of the selected component
    coords = np.where(component_mask)
    
    if len(coords[0]) == 0:
        # No valid component found, return empty results
        return None, 0, None, (np.array([]), np.array([]))
    
    # Calculate bounding box
    min_y, max_y = np.min(coords[0]), np.max(coords[0])
    min_x, max_x = np.min(coords[1]), np.max(coords[1])
    bbox = [min_x, min_y, max_x - min_x, max_y - min_y]
    
    # Calculate area
    area = len(coords[0])
    
    # Calculate centroid
    centroid = [np.mean(coords[1]), np.mean(coords[0])]
    
    # Return connected components as (y_coords, x_coords)
    cc = (coords[0], coords[1])
    
    return bbox, area, centroid, cc
