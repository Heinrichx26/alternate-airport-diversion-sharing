"""Bhambay, Büke and Mukhopadhyay, Definition 2.1."""


def choose(sites, queues, service, generator):
    best=min((queues[site],service[site]) for site in sites)
    return generator.choice([site for site in sites if (queues[site],service[site])==best])
