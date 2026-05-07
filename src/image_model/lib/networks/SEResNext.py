import torch
from monai.networks.nets import SEResNext50, SEResNext101
#   base_model = monai.networks.nets.SEResNext50(spatial_dims=3, in_channels=4, num_classes=args.n_intervals)
        
def se_resnext50(**kwargs):
    model = SEResNext101(**kwargs)
    # repalce last layer to identiy layer
    model.last_linear = torch.nn.Identity()
    return model
