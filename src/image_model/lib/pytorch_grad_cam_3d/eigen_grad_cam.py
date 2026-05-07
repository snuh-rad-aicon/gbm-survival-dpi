import numpy as np
from .base_cam import BaseCAM
from .utils.svd_on_activations import get_3d_projection

# Like Eigen CAM: https://arxiv.org/abs/2008.00299
# But multiply the activations x gradients


class EigenGradCAM(BaseCAM):
    def __init__(self, model, target_layers, 
                 reshape_transform=None):
        super(EigenGradCAM, self).__init__(model, target_layers,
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
        return get_3d_projection(grads * activations)
