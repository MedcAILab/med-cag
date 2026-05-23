import torch
import os
from config import project_path
from .ResNet2d import generate_model
from .ResNet3d import generate_model_3d
from .CBM2d import CBM2d
from .CBM3d import CBM3d
from .ConceptCLIP import ConceptCLIP
from .ConceptCLIP_MS import ConceptCLIP_MS
from .DenseNet2d import densenet121_2d
from .DenseNet3d import densenet121_3d
from .CEM2d import CEM2d
from .CEM3d import CEM3d
from .CCBM2d import CCBM2d
from .CCBM3d import CCBM3d

ResNet2d_50 = generate_model(model_depth=50, n_classes=1)
ResNet3d_50 = generate_model_3d(model_depth=50,n_classes=1)

DenseNet2d_121 = densenet121_2d(num_classes=1)
DenseNet3d_121 = densenet121_3d(num_classes=1)
