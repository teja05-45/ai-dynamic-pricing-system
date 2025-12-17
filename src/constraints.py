def apply_constraints(price, cost, min_margin=0.2, max_discount=0.3, base_price=None):
    if (price - cost) / price < min_margin:
        return False

    if base_price and (base_price - price) / base_price > max_discount:
        return False

    return True
