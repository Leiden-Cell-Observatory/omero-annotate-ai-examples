"""Architecture of the bioimage.io packages: the Cellpose-SAM network (cellpose.vit.CPSAM, Cellpose 4.2.1)
returning only its flow tensor (dY, dX, cell probability). CPSAM also returns a style tensor of zeros,
kept upstream for backwards compatibility; it carries no information and is dropped here."""
from cellpose.vit import CPSAM


class CellposeSAMFlows(CPSAM):
    def forward(self, x):
        return super().forward(x)[0]
