import numpy as np
from .base_cam import BaseCAM


class GradCAM(BaseCAM):
    def __init__(self, model, target_layers,
                 reshape_transform=None):
        super(
            GradCAM,
            self).__init__(
            model,
            target_layers,
            reshape_transform)
    
    def get_cam_weights(self,
                        input_tensor,
                        target_layer,
                        target_category,
                        activations,
                        grads):
        grads = grads.clip(min=np.quantile(grads, 0.01), max=np.quantile(grads, 0.99))
        activations = activations.clip(min=np.quantile(activations, 0.01), max=np.quantile(activations, 0.99))
        return np.mean(grads, axis=(2, 3, 4))
