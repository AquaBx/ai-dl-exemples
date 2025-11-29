from tqdm.notebook import tqdm
import torch
import numpy as np
import matplotlib.pyplot as plt

class Learner:
    def __init__(self, optimizer, criterion = torch.nn.MSELoss(), iter_max = 100):
        self.iter_max = iter_max
        self.optimizer = optimizer
        self.criterion = criterion

    def learn(self, model, dataset):

        iterator = tqdm()

        learning = True
        while learning:
            for x,y in dataset:
                ŷ = model(x)
                self.optimizer.zero_grad()
                loss = self.criterion(y,ŷ)
                loss.backward()
                self.optimizer.step()
            i+=1
            iterator.step(1)

            if (i%100 == 0):
