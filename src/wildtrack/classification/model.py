import time
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights, convnext_tiny, ConvNeXt_Tiny_Weights
from torchvision import transforms


class Letterbox:
    # Lưu kích thước canvas chuẩn hóa đầu vào.
    def __init__(self, size=224):
        self.size = size

    # Áp dụng phép tiền xử lý đã cấu hình lên ảnh đầu vào.
    def __call__(self, image):
        return ImageOps.pad(image.convert('RGB'),(self.size,self.size),method=Image.Resampling.BILINEAR,color=(0,0,0))


# Tạo pipeline đưa ảnh về tensor chuẩn hóa.
def transform(training=False, *, size=224):
    ops = [Letterbox(size)]
    if training:
        ops += [transforms.RandomHorizontalFlip(),transforms.ColorJitter(brightness=0.15,contrast=0.15)]
    return transforms.Compose(ops+[transforms.ToTensor(),transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])


# Tạo backbone và thay đầu phân lớp theo số lớp.
def build_model(classes, pretrained=False, *, architecture='resnet18'):
    if architecture == 'convnext_tiny':
        model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None)
        model.classifier[2] = nn.Linear(768, classes)
        return model
    if architecture != 'resnet18':
        raise ValueError('Unsupported checkpoint architecture')
    model = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    model.fc = nn.Linear(512,classes)
    return model


class GatedClassifier(nn.Module):
    """Combine a fixed species network with a learned, calibrated unknown head."""
    # Ghép mạng phân loại với đầu Unknown đã học.
    def __init__(self, base, saved_gate):
        super().__init__()
        self.base=base
        self.gate=nn.Sequential(nn.Linear(512,int(saved_gate['hidden'])),nn.ReLU(),nn.Dropout(.1),nn.Linear(int(saved_gate['hidden']),1))
        self.gate.load_state_dict(saved_gate['head'])
        self.register_buffer('mean',saved_gate['mean'].float())
        self.register_buffer('std',saved_gate['std'].float())
        self.register_buffer('bias',torch.tensor(float(saved_gate['bias'])))
        if self.mean.shape!=(512,) or self.std.shape!=(512,) or not torch.isfinite(self.mean).all() or not torch.isfinite(self.std).all() or not torch.isfinite(self.bias) or (self.std<=0).any():
            raise ValueError('Invalid unknown-head normalization')

    # Tính đầu ra của mạng từ tensor đầu vào.
    def forward(self, x):
        for module in list(self.base.children())[:-1]:x=module(x)
        features=x.flatten(1)
        species=self.base.fc(features).log_softmax(1)
        unknown_logit=self.gate((features-self.mean)/self.std).squeeze(1)-self.bias
        known=species+nn.functional.logsigmoid(-unknown_logit)[:,None]
        unknown=nn.functional.logsigmoid(unknown_logit)[:,None]
        return torch.cat((known,unknown),dim=1)


class Predictor:
    # Nạp checkpoint, mapping lớp và pipeline tiền xử lý.
    def __init__(self, checkpoint, device=None):
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        if self.device.type == 'cpu' and torch.get_num_threads() > 4:
            torch.set_num_threads(4)
        saved = torch.load(checkpoint,map_location='cpu',weights_only=True)
        supported_transforms = {'letterbox224-imagenet-v1':224, 'letterbox384-imagenet-v1':384}
        if saved.get('architecture') not in {'resnet18','convnext_tiny'} or saved.get('transform') not in supported_transforms:
            raise ValueError('Unsupported checkpoint architecture or preprocessing')
        self.mapping = saved['class_to_idx']
        self.classes = sorted(self.mapping,key=self.mapping.get)
        if list(range(len(self.classes))) != [self.mapping[c] for c in self.classes]:
            raise ValueError('Invalid checkpoint class mapping')
        self.model = build_model(len(self.classes), architecture=saved['architecture'])
        self.model.load_state_dict(saved['model'])
        if 'unknown_gate' in saved:
            if saved['architecture']!='resnet18' or len(self.classes)!=18 or 'unknown' in self.mapping:
                raise ValueError('Unknown gate requires exactly 18 target classes')
            self.model=GatedClassifier(self.model,saved['unknown_gate'])
            self.mapping=dict(self.mapping,unknown=18)
            self.classes=self.classes+['unknown']
        self.model.to(self.device).eval()
        self.transform = transform(size=supported_transforms[saved['transform']])

    # Dự đoán nhãn và xác suất cho một ảnh.
    def predict(self, image):
        return self.predict_batch([image])[0]

    # Chia danh sách ảnh thành các batch để dự đoán.
    def predict_batch(self, images, batch_size=8):
        if batch_size < 1: raise ValueError('batch_size must be positive')
        predictions=[]
        for offset in range(0,len(images),batch_size):
            predictions.extend(self._predict_batch(images[offset:offset+batch_size]))
        return predictions

    # Chạy model và tính xác suất cho một batch ảnh.
    def _predict_batch(self, images):
        if self.device.type == 'cuda': torch.cuda.synchronize()
        start=time.perf_counter()
        tensor=torch.stack([self.transform(Image.fromarray(np.asarray(image))) for image in images]).to(self.device)
        with torch.inference_mode():
            batch=self.model(tensor).softmax(dim=1).cpu().numpy()
        if self.device.type == 'cuda': torch.cuda.synchronize()
        elapsed=(time.perf_counter()-start)*1000/len(images)
        predictions=[]
        for probabilities in batch:
            index=int(probabilities.argmax())
            is_unknown=self.classes[index]=='unknown'
            predictions.append(dict(class_id=index,class_name='Unknown' if is_unknown else self.classes[index],is_unknown=is_unknown,probabilities=probabilities.tolist(),
                                    confidence=float(probabilities[index]*100),inference_ms=elapsed))
        return predictions
