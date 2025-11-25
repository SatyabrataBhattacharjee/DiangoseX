import timm
import torch.nn as nn

def build_model(num_classes=4, pretrained=True):
    model = timm.create_model('efficientnet_b0', pretrained=pretrained, in_chans=1)
    # replace classifier
    nfeat = model.get_classifier().in_features
    model.reset_classifier(num_classes, pool_type='avg')
    return model
