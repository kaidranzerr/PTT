# torch.tensor turns a list of rows into 1 grid 
# pytorch counts them from 0 , the shape gives their size
# torch.zeros(2,3)
# torch.ones(2,3)
# torch.full((2,3) , 7.0)
# torch.eye(3) --> 3x3 grid with 1s on the diagonal and 0 every where else
# torch.rand(2,3)
# torch.randn(2,3) --> draws them around 0 from a bell curve
# torch.arange(12)
# tensor is a grid of numbers and their and their shape says how many their are along each dim 
# for picking a desired grid cell or cells just play with the indexing 
# where for finding out where the condition is True and do the change in that and leave everything else as it is
# average --> fares.mean((dim=0).shape)    averages that axis way
# fares.max(dim=1) , max(dim) -> (values , indices)
# fares.topk(3 , dim = 1) --> returns 3 largest in order --> ascending
# fares.T.shape
# fares.reshape(3,4,3).mean(dim=2)
# fares.flatten().shape()
# view changes shape like reshape and permutes reorders like Transpose
# add an axis of size 1 --> unsqueeze and drop that axis of 1 -->  squeeze
# m and f as a table of pairs --> torch.stack([m,f], dim=1)
# print(torch.cat([m,f].shape)) --> glue them end to end
# weights --> all the numbers a model learns , pytorch call them parameters
# one w and one b used for every ride and that's called broadcasting 

# loss functions 
# only the misses go into the loss
# gradient descent --> compute the gradient and then step against it
# error = pred - f
# dw = 2 * (err * m).mean()
# db = 2 * err.mean()
# autograd will do this for us
# learning rate 
# new = old - lr x gradient
# requires_grad = True: start recording 
# Autograd records what you compute from w and b
# compute the loss and call loss.backward() again
# backward accumulates gradients so we need to zero them
# w.grad , b.grad = None , None 


# update without recording --> the update is not part of the graph
# dont record the update
# with torch.no_grad():
#     w -= lr * w.grad
#     b -= lr * b.grad

# autograd records every operation, then walks the record backward to fill.grad

# pred = model(m)
# loss = loss_fn(pred , f)
# loss.backward()

# opt = torch.optim.SGD([w,b], lr=lr)
# opt.step() --> update every weight
# opt.zero_grad() --> .grad = None , for every weight


# forward, then model(m)
# calling the model runs forward

# what nn.Module gives every model --> 1 container holds your weights and every model gets the tools on this card
# layer --> building block with it's own weight

# net.named_parameters() --> list every weight by name

# nn.MSELoss --> built in , call it on prediction and on target

# for step in range(1000):
#     pred = model(m)
#     loss = loss_fn(pred,f)
#     loss.backwards()
#     opt.step()
#     opt.zero_grad()


# using the model --> trained weights , recording odd
# with torch.no_grad():
    # print(model(torch.tensor([1.0,5.0,1.0])))

# torch.save(model.state_dict() , "fare_model.pt")
# save_dict holds the trained weights by name

# x = m[: , None] --> fixes the size problem
# dataloader --> for batches

# loader = DataLoader(TensorDataset(m[:,None] , f[:,None]) , batch_size=12 , shuffle = True)
# epochs --> 1 trip through all 3 batches --> one epoch
# predict , measure the loss , backward , step , clear

# where we can get menu --> optimizer , model , loss
# SGD , momentum , Nesterov , Adagrad , RMSprop , Adam , AdamW , NAdam

# Activations --> how a model bends , 1 between 2 linear layers and the line can curve
# a small function applied to every number between 2 layers
# they provide non linearity
# ReLU , GELU , Sigmoid , Tanh , Softmax
# -ve --> 0, keeps the rest , smooth ReLU with a small dip below 0 , squashes any number into 0 and 1 , squashes any number into -1 and 1 , turns a row into probabilities that adds upto 1

# Loss --> MSELoss , L1Loss , HuberLoss --> numbers
# for categories --> CrossEntropyLoss  --> for picking 1 category out of several , BCEWithLogitsLoss()  --> for a yes or no

# for numbers swapping 1 in is a single line