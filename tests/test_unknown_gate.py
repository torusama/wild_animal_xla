import unittest

import torch
from torch import nn
from wildtrack.classification.model import GatedClassifier


class Base(nn.Module):
    # Khởi tạo dữ liệu và cấu hình cho đối tượng.
    def __init__(self):
        super().__init__();self.pool=nn.AdaptiveAvgPool2d((1,1));self.fc=nn.Linear(512,18)
    # Tính đầu ra của mạng từ tensor đầu vào.
    def forward(self,x):return self.fc(self.pool(x).flatten(1))


class GateTests(unittest.TestCase):
    # Tạo đầu Unknown giả lập cho kiểm thử.
    def gate(self,constant):
        head=nn.Sequential(nn.Linear(512,64),nn.ReLU(),nn.Dropout(.1),nn.Linear(64,1))
        with torch.no_grad():
            head[3].weight.zero_();head[3].bias.fill_(constant)
        return dict(head=head.state_dict(),mean=torch.zeros(512),std=torch.ones(512),bias=0.,hidden=64)

    # Kiểm tra cổng Unknown giữ xác suất có điều kiện của loài.
    def test_preserves_conditional_species_probabilities_and_weights(self):
        torch.manual_seed(42);base=Base();before={k:v.clone() for k,v in base.state_dict().items()}
        wrapped=GatedClassifier(base,self.gate(-10)).eval();x=torch.randn(3,512,1,1)
        with torch.inference_mode():
            expected=base(x).softmax(1);actual=wrapped(x).softmax(1)
        self.assertEqual(actual.shape,(3,19))
        torch.testing.assert_close(actual.sum(1),torch.ones(3))
        torch.testing.assert_close(actual[:,:18]/actual[:,:18].sum(1,keepdim=True),expected)
        self.assertTrue(all(torch.equal(v,base.state_dict()[k]) for k,v in before.items()))
        self.assertTrue(torch.equal(actual.argmax(1),expected.argmax(1)))

    # Kiểm tra Unknown là đầu ra được học của mạng.
    def test_unknown_is_a_learned_output(self):
        model=GatedClassifier(Base(),self.gate(10)).eval()
        with torch.inference_mode():prob=model(torch.zeros(1,512,1,1)).softmax(1)
        self.assertEqual(int(prob.argmax(1)),18)
        self.assertGreater(float(prob[0,18]),.99)

    # Kiểm tra từ chối tham số chuẩn hóa không hợp lệ.
    def test_invalid_normalization_rejected(self):
        gate=self.gate(0);gate['std'][0]=0
        with self.assertRaises(ValueError):GatedClassifier(Base(),gate)


if __name__=='__main__':unittest.main()
