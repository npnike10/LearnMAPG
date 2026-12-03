from math import log, floor


class BaseRange:
    def __init__(self, low, high, base, max_num):
        self.digs = [i for i in range(base)]
        self.current = low
        self.high = high
        self.base = base
        self.digs_len = floor(log(max_num, base)) + 1 if max_num > 0 else 1

    def __iter__(self):
        return self

    def __next__(self):

        if self.current > self.high:
            raise StopIteration
        else:
            self.current += 1
            return self.int2base(self.current - 1, self.base)

    def int2base(self, x, base):
        if x < 0:
            sign = -1
        elif x == 0:
            return [0] * self.digs_len
        else:
            sign = 1
        x *= sign
        digits = []
        while x:
            digits.append(self.digs[int(x % base)])
            x = x // base

        digits = digits[::-1]
        return [0]*(self.digs_len - len(digits)) + digits


if __name__ == '__main__':
    for c in BaseRange(0, 25, 5, 25):
        print(c)
