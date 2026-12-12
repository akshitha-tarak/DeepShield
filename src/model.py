# import torch.nn as nn
# from torchvision import models

# def get_model():
#     model = models.efficientnet_b0(weights=None)

#     model.classifier[1] = nn.Linear(
#         model.classifier[1].in_features,
#         3
#     )

#     return model
import torch.nn as nn
from torchvision import models

def get_model():
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features, 3
    )
    return model