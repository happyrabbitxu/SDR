def draw(size,x,y) 
#set chinese fronts and fix minus
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]  # 雅黑优先，黑体兜底
plt.rcParams["axes.unicode_minus"] = False                       # 
plt.figure(figsize=size)
