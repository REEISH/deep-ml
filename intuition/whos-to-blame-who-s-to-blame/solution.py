def effect(paths):
    # paths: every route from the input to the output,
    #        each a list of its stages' rates, in order
    # return how much the output moves per 1 unit of nudge at the input
    prod = []
    for path in paths:
        curr = 1
        for item in path:
            curr *= item
        prod.append(curr)
    return sum(prod)
