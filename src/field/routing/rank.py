"""Banerjee, Budhiraja and Estevez, equation (1.1), marginal shortest queue."""


def choose(sites, queues, scale, generator):
    ordered=sorted(sites,key=lambda site:(queues[site],site))
    if generator.random()<1/scale**.5:
        return ordered[0]
    return generator.choice(ordered)
