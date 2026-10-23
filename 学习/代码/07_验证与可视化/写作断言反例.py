"""以自构造小例检验三种论文断言；不是原论文模型或真实数据复现。"""
from collections import Counter
from itertools import product
from pathlib import Path
import json

root = Path(__file__).resolve().parents[2]
out = root / '学习/10_论文写作风格模型/迁移演练结果.json'

# 同分布≠逐样本准确：置换保持直方图而打乱对应关系。
observed = [1, 2, 3, 4]
predicted = [4, 3, 2, 1]
mae = sum(abs(a-b) for a, b in zip(observed, predicted)) / len(observed)
assert Counter(observed) == Counter(predicted) and mae == 2

# 高整体准确率≠少数类识别：保留原始失衡比例，显式报告混淆计数。
tn, fp, fn, tp = 90, 0, 10, 0
accuracy = (tp+tn) / (tn+fp+fn+tp)
recall_positive = tp / (tp+fn)
f1_positive = 2*tp / (2*tp+fp+fn)
f1_negative = 2*tn / (2*tn+fp+fn)
macro_f1 = (f1_positive+f1_negative) / 2
assert accuracy == .9 and recall_positive == 0 and abs(macro_f1 - 9/19) < 1e-12

# 可行≠最优：两个品类需求均为2，两仓容量均为4，固定租金分别7和5。
demand = [2, 2]
capacities = [4, 4]
rents = [7, 5]
def evaluate(assignment):
    loads = [sum(demand[i] for i, w in enumerate(assignment) if w == j) for j in range(2)]
    feasible = all(a <= b for a, b in zip(loads, capacities))
    cost = sum(rents[j] for j in set(assignment))
    return {'assignment': list(assignment), 'loads': loads, 'feasible': feasible, 'cost': cost}
candidates = [evaluate(a) for a in product(range(2), repeat=2)]
greedy = evaluate((0, 0))
best = min((a for a in candidates if a['feasible']), key=lambda a: a['cost'])
assert greedy['feasible'] and greedy['cost'] == 7 and best['cost'] == 5
report = {
    '性质': '自构造反例与小规模穷举；非原论文真实数据复现',
    '分布不能证明个体预测': {'观测': observed, '预测': predicted, '边际分布相同': True, 'MAE': mae},
    '整体准确率不能证明少数类召回': {'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp, 'accuracy': accuracy,
        'positive_recall': recall_positive, 'positive_F1': f1_positive, 'macro_F1': macro_f1},
    '可行性不能证明全局最优': {'候选方案': candidates, '贪心方案': greedy, '穷举最优': best,
        '相对最优值差距': (greedy['cost']-best['cost'])/best['cost']},
    '检查通过': True,
}
out.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
print(json.dumps(report, ensure_ascii=False, indent=2))
