"""Lightweight association analysis for transaction/basket datasets."""
from collections import Counter
from itertools import combinations
import math


def analyze_baskets(df, min_support=0.01, max_pairs=20):
    transactions = []
    for _, row in df.iterrows():
        items = {str(v).strip() for v in row.tolist() if v is not None and str(v).strip() and str(v).lower() != 'nan'}
        if items:
            transactions.append(items)
    if not transactions:
        raise ValueError('No non-empty transactions/items were found in this market-basket file.')
    item_counts = Counter()
    pair_counts = Counter()
    for basket in transactions:
        item_counts.update(basket)
        pair_counts.update(combinations(sorted(basket), 2))
    n = len(transactions)
    threshold = max(2, math.ceil(n * min_support))
    top_items = [{"item": item, "count": count, "support": round(count/n, 6)}
                 for item, count in item_counts.most_common(20)]
    rules = []
    for (a, b), count in pair_counts.items():
        if count < threshold:
            continue
        support = count/n
        pa = item_counts[a]/n
        pb = item_counts[b]/n
        rules.append({"antecedent": a, "consequent": b, "support": round(support, 6),
                      "confidence": round(count/item_counts[a], 6),
                      "reverse_confidence": round(count/item_counts[b], 6),
                      "lift": round(support/(pa*pb), 6) if pa and pb else 0,
                      "count": count})
        rules.append({"antecedent": b, "consequent": a, "support": round(support, 6),
                      "confidence": round(count/item_counts[b], 6),
                      "reverse_confidence": round(count/item_counts[a], 6),
                      "lift": round(support/(pa*pb), 6) if pa and pb else 0,
                      "count": count})
    rules.sort(key=lambda x: (x['lift'], x['confidence'], x['support']), reverse=True)
    return {"analysis_type": "market_basket_association_rules", "transaction_count": n,
            "unique_items": len(item_counts), "min_support": min_support,
            "top_items": top_items, "association_rules": rules[:max_pairs],
            "note": "Association analysis uses observed transactions. It does not train a supervised prediction model and does not require a target column."}
