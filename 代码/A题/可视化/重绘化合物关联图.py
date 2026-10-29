"""按连通分量分区展示既有网络，保持节点和边不变。"""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
import networkx as nx
from matplotlib.lines import Line2D
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import ROOT
from 可视化.论文样式 import configure,save_figure,COLORS
import matplotlib.pyplot as plt

def main():
    base=ROOT/'结果/A题/02_化合物风味分析/关联_v1'
    nodes=pd.read_csv(base/'节点身份与化学来源.csv').set_index('feature')
    edges=pd.read_csv(base/'共表达图边.csv')
    g=nx.Graph();g.add_nodes_from(nodes.index)
    for e in edges.itertuples():g.add_edge(e.source,e.target,sign=int(e.sign))
    components=sorted(nx.connected_components(g),key=lambda c:(-len(c),sorted(c)))
    biggest=components[0]; others=[c for c in components[1:] if len(c)>1]; single=sorted(next(iter(c)) for c in components if len(c)==1)
    assert len(g)==231 and g.number_of_edges()==266 and len(biggest)==99 and len(others)==12 and len(single)==101
    assert sum(map(len,others))==31
    configure();fig=plt.figure(figsize=(6.0,4.8),layout='constrained')
    axs=[fig.add_subplot(111)]
    def draw(ax,subset,pos,size=20):
        sub=g.subgraph(subset)
        for sign,color,style in [(1,COLORS['primary'],'solid'),(-1,COLORS['warning'],'dashed')]:
            es=[(u,v) for u,v,d in sub.edges(data=True) if d['sign']==sign]
            nx.draw_networkx_edges(sub,pos,edgelist=es,ax=ax,edge_color=color,style=style,width=.7,alpha=.55)
        order=list(sub.nodes())
        nx.draw_networkx_nodes(sub,pos,nodelist=order,ax=ax,node_size=size,
            node_color=[COLORS['primary'] if nodes.loc[n,'eligible_compound'] else COLORS['baseline'] for n in order],
            edgecolors='white',linewidths=.3)
    main=g.subgraph(biggest).copy();pos=nx.spring_layout(main,seed=2603529,iterations=250,weight=None)
    draw(axs[0],biggest,pos,size=22)
    axs[0].set_axis_off();axs[0].set_aspect('equal')
    handles=[Line2D([],[],marker='o',linestyle='',color=COLORS['primary'],label='候选化合物'),
             Line2D([],[],marker='o',linestyle='',color=COLORS['baseline'],label='辅助测量'),
             Line2D([],[],color=COLORS['primary'],lw=1,label='正相关'),
             Line2D([],[],color=COLORS['warning'],lw=1,ls='--',label='负相关')]
    fig.legend(handles=handles,loc='outside lower center',ncol=4,fontsize=8,frameon=False)
    save_figure(fig,ROOT/'结果/A题/04_论文图表/学术配色_v2/02_第二问','化合物相关网络')

if __name__=='__main__':main()
