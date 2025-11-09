import time

from data17 import Data
from model import ResFCN
from utils.transform import *
from loss import DataUncertaintyBCELoss

from torch.autograd import Variable


batch_size = 16
num_worker = 8
lr = 4e-3
momentum = 0.9
weight_decay = 0.0005
epochs  = 300
root= "data/"

if __name__=='__main__':


    dataset = Data(root)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_worker,
    )
    Net = ResFCN()#.cuda()

    optimizer = torch.optim.SGD(Net.parameters(), lr=lr,
                                momentum=momentum, weight_decay=weight_decay)

    for epoch in range(epochs):
        Net.train()
        for batch_i, (img, label1, label2, label3) in enumerate(dataloader):
            start_time = time.time()
            batches_done = batch_i + 1
            img = Variable(img.float())#.cuda()
            label1 = label1.float()#.cuda()
            label2 = label2.float()#.cuda()
            label3 = label3.float()#.cuda()

            mu, sigma1,sigma2,sigma3 = Net(img)

            DUBCELoss = DataUncertaintyBCELoss()
            loss1 = DUBCELoss(mu, sigma1, label1)
            loss2 = DUBCELoss(mu, sigma2, label2)
            loss3 = DUBCELoss(mu, sigma3, label3)
            loss = loss1+loss2+loss3

            end_time = time.time()
            t = end_time - start_time

            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            print("epoch:", epoch, " batch_i:", batch_i, " time:", t, " loss:", loss)
            torch.cuda.empty_cache()
        parapth = "check/" + str(epoch) + ".pth"
        torch.save(Net.state_dict(), parapth)
