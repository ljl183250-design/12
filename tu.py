import networkx as nx
import matplotlib.pyplot as plt
import numpy as np

# 定义邻接矩阵
adj_matrix = np.array([
    [0, 1, 0, 1, 0],
    [1, 0, 1, 2, 0],
    [0, 1, 0, 2, 1],
    [1, 2, 2, 0, 1],
    [0, 0, 1, 1, 0]
])

# 创建图对象
G = nx.from_numpy_array(adj_matrix)

# 绘制图形（spring_layout 是一种节点布局算法，可根据需求更换，如 circular_layout 等 ）
pos = nx.spring_layout(G)
# 带权边绘制，edge_labels 提取边的权重
edge_labels = nx.get_edge_attributes(G, 'weight')
nx.draw_networkx(G, pos)
nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels)

plt.axis('off')
plt.show()