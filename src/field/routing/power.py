"""Varma, Castro and Maguluri: shortest queue in a uniform sample."""


def choose(sites, queues, size, generator):
    sampled=generator.choices(sites,k=size)
    best=min(queues[site] for site in sampled)
    return generator.choice([site for site in sampled if queues[site]==best])


def distinct(sites, queues, size, generator):
    sampled=generator.sample(sites,min(len(sites),size))
    best=min(queues[site] for site in sampled)
    return generator.choice([site for site in sampled if queues[site]==best])
