import numpy as np
from .base_cam import BaseCAM
from .utils.svd_on_activations import get_3d_projection

# https://ieeexplore.ieee.org/document/9462463


class LayerCAM(BaseCAM):
    def __init__(
            self,
            model,
            target_layers,
            reshape_transform=None):
        super(
            LayerCAM,
            self).__init__(
            model,
            target_layers,
            reshape_transform)

    def get_cam_image(self,
                      input_tensor,
                      target_layer,
                      target_category,
                      activations,
                      grads,
                      eigen_smooth):
        grads = grads.clip(min=np.quantile(grads, 0.01), max=np.quantile(grads, 0.99))
        activations = activations.clip(min=np.quantile(activations, 0.01), max=np.quantile(activations, 0.99))
        spatial_weighted_activations = np.maximum(grads, 0) * activations

        if eigen_smooth:
            cam = get_3d_projection(spatial_weighted_activations)
        else:
            cam = spatial_weighted_activations.sum(axis=1)
        return cam
