import torch
import matplotlib.pyplot as plt
t = torch.linspace(0.01, 0.99, steps=100)
beta = 1 - t #torch.cos(0.5*torch.pi * t)
dot_beta = -1#-0.5*torch.pi*torch.sin(0.5*torch.pi * t)
alpha = t #torch.sin(0.5*torch.pi * t)
dot_alpha = 1 #0.5*torch.pi * torch.cos(0.5*torch.pi * t)

A_t = 1/(beta**2*dot_alpha/alpha - dot_beta/beta) # (B, 1)
C_t = (dot_beta/beta) # (B, 1
D_t = dot_alpha - dot_beta/beta * alpha

plt.plot(t, beta, label="beta")
plt.plot(t, alpha, label="alpha")
plt.plot(t, A_t, label="A")
plt.plot(t, C_t, label="C")
plt.plot(t, D_t, label="D")
plt.legend()
plt.tight_layout()
plt.xlim(0, 1)
plt.yscale("symlog")
plt.savefig("vis_coeff.png")