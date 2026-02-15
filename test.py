import matplotlib.pyplot as plt
import numpy as np
from paper import Paper, Segment, Vec2
from data.origami_sampler import OrigamiSampler

'''
 = Segment(Vec2(0, 0), Vec2(1, 1.5))
        s = paper.fold(s)
        print(s)


sampler = OrigamiSampler((64, 64))
paper = []

for i in range(1000):
    dict = None
    while dict is None:
        dict = sampler.sample(1)
    paper.append(dict["target_mask"])

for i in range(5):
    plt.imshow(paper[i], cmap = "gray")
    plt.title("Check")
    plt.show()
'''

my_paper = Paper()
img = my_paper.rasterize(128, 128, 0.0)
img_array = np.array(img).reshape(128, 128)

plt.imshow(img_array, cmap = 'gray', origin = 'lower')
plt.title("Empty paper")
plt.show()

seg = Segment(Vec2(0.5, 0.0), Vec2(0.5, 1.0))
fold = my_paper.fold(seg)

if fold:
    print("yessir")
else:
    print("fold failed")

result_img = np.array(my_paper.rasterize(128, 128, 0.0)).reshape(128, 128)
plt.imshow(result_img, cmap = 'gray', origin = 'lower')
plt.show()