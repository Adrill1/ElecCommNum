import math
import numpy as np
import matplotlib.pyplot as plt

SF = 7

file = open("imageS.bmp", "rb")
data = file.read()

print(data) #envoyer RF

file2 = open("imageRecue.bmp", "wb")
file2.write(file.read())

for i in data:
    print(i)
    print(" ")


def single_chirp(inputValue, f0, Bandwidth, SymbolPeriod, fe):
    chirpRate = Bandwidth / SymbolPeriod # chirp rate, Hz/s
    nbEchantillons = int(fe * SymbolPeriod)
    resultingSignal = []
    frequencies = []    #for printing / plotting to verify
    te = 1/fe
    offset = inputValue / ((2**SF)-1)
    print("offset: ", offset, "Hz, chirpRate: ", chirpRate, "Hz/s")
    for i in range(0, nbEchantillons, 1):
        t = te*i
        f = f0 + (chirpRate*t) + offset
        if(f > (f0 + (Bandwidth/2))):
            f -= Bandwidth
        elif(f < (f0 + (Bandwidth/2))):
            f += Bandwidth
        resultingSignal.append(math.cos(2*3.1415*f*t))
        frequencies.append(f / Bandwidth)
    return resultingSignal, frequencies

res, freqs = single_chirp(30, 15e3, 20e3, 6.4e-3, 1e6)

N = len(res)

X = np.fft.rfft(res)             # spectrum, positive frequencies only
f = np.fft.rfftfreq(N, d=(1/30e3))    # frequency axis: 0 ... 

mag = np.abs(X) * 2 / N        # scale so a sine of amplitude A shows peak A
mag[0] /= 2                    # DC term shouldn't be doubled

plt.plot(f, mag)
plt.xlabel("Frequency (Hz)")
plt.ylabel("Amplitude")
plt.grid(True)
plt.show()

t = np.arange(N) * (1/1e6)   # [0, T, 2T, ..., (N-1)T]

plt.plot(t, res)
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.grid(True)
plt.show()

plt.plot(t, freqs)
plt.xlabel("Time(s)")
plt.ylabel("Freq(Hz)")
plt.grid(True)
plt.show()
