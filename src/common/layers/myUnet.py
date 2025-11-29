import torch 
from itertools import pairwise

class Block(torch.nn.Module):
    def __init__(self, a_channels,b_channels):
        super().__init__()

        self.block = torch.nn.Sequential(
            torch.nn.Conv2d(a_channels, b_channels, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(b_channels, b_channels, kernel_size=3, padding=1),
            torch.nn.ReLU(),
        )

    def forward(self, data):
        return self.block(data)

class Unet(torch.nn.Module):

    def __init__(self, layers):
        super().__init__()

        assert len(layers) >= 3

        self.reducer = torch.nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoders = torch.nn.ParameterList(Block(a,b) for a,b in pairwise(layers))
        self.decoders = torch.nn.ParameterList(Block(b,a) for a,b in pairwise(layers))
        self.upscalers = torch.nn.ParameterList(torch.nn.ConvTranspose2d(b, a, kernel_size=2, stride=2) for a,b in pairwise(layers[1:]))

    def forward(self,data):

        encoded = [self.encoders[0](data)]

        for encoder in self.encoders[1:]:
            encoded.append(encoder(self.reducer(encoded[-1])))

        decoded = encoded[-1]
        
        for i in range(len(self.decoders)-1):
            upscaled = self.upscalers[-i-1](decoded)
            concated = torch.cat([upscaled,encoded[-i-2]], dim=1)
            decoded = self.decoders[-i-1](concated)

        return torch.tanh( self.decoders[0](decoded) )

# layers = [3,64,128]

# model = Unet(layers)

# img = torch.randn(1,3,128,128)

# retour = model(img)

# print(img.shape, retour.shape)