Graceful shutdown stops accepting, drains the queue, then exits. A process that exits on the
signal leaves callers with an accepted request and no answer, which is the worst shape a
shutdown can take.
