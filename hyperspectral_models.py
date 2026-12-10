import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from math import floor
        
class OneDConv_regressor(nn.Module):
    def __init__(self, hsize=273):
        super(OneDConv_regressor, self).__init__()

        c1 = 16
        c2 = 32
        ker = 9
        
        self.hsize = hsize
        
        shape = hsize
        if hsize>=2:
            shape = int(floor(hsize/2))
        if hsize>=4:
            shape = int(floor(shape/2))

        pen = 10

        self.conv1 = nn.Conv1d(1, c1, ker, padding = 'same')
        self.conv2 = nn.Conv1d(c1, c2, ker, padding = 'same')
        self.fc1 = nn.Linear(shape*c2 ,pen )
        self.fc2 = nn.Linear(pen, 1)


    def forward(self, x):

        x = self.conv1(x)
        x = F.relu(x)
        if self.hsize>=2:
            x = F.max_pool1d(x, 2)
        x = self.conv2(x)

        x = F.relu(x)
        
        if self.hsize>=4:
            x = F.max_pool1d(x, 2)

        x = torch.flatten(x,1)

        x = self.fc1(x)
        x = F.relu(x)
        
        x = self.fc2(x)

        return x

