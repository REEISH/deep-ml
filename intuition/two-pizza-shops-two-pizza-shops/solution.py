import numpy as np

def move_shops(homes, shops):
    # homes: [x, y] for each home; each orders from its nearest shop
    # shops: [x, y] for each pizza shop
    # move every shop once so its customers' squared walks add up to the least
    # (a shop nobody orders from stays put); return the new [x, y] of each shop
    if not shops:
        return []
    if not homes:
        return [list(map(float, s)) for s in shops]
    homes_arr = np.asarray(homes, dtype=float)
    shops_arr = np.asarray(shops, dtype=float)
    dists = np.sum((homes_arr[:, None, :] - shops_arr[None, :, :]) ** 2, axis=2)
    nearest_shop = np.argmin(dists, axis=1)
    new_shops = []
    for idx in range(len(shops_arr)):
        customers = homes_arr[nearest_shop == idx]
        if len(customers) > 0:
            new_shops.append(customers.mean(axis=0).tolist())
        else:
            new_shops.append(shops_arr[idx].tolist())
    return new_shops
    
    
