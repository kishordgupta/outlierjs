from pyod.models.loci import LOCI

from common import dataset, save, scores


def generate():
    Xs_train, Xs_test, _, _ = dataset("data_small")
    save("loci",
         default=scores(LOCI(), Xs_train, Xs_test),
         alpha08_k2=scores(LOCI(alpha=0.8, k=2), Xs_train, Xs_test),
         alpha03_k4=scores(LOCI(alpha=0.3, k=4), Xs_train, Xs_test))
