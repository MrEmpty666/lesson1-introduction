import torch
import time

def time_cpu(func, n_warmup=3, n_runs=10):
    """Среднее время выполнения на CPU в мс."""
    for _ in range(n_warmup):
        func()
    start = time.perf_counter()
    for _ in range(n_runs):
        func()
    return (time.perf_counter() - start) / n_runs * 1000


def time_gpu(func, n_warmup=3, n_runs=10):
    """Среднее время выполнения на GPU в мс."""
    for _ in range(n_warmup):
        func()
    torch.cuda.synchronize()
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    start_event.record()
    for _ in range(n_runs):
        func()
    end_event.record()
    torch.cuda.synchronize()
    return start_event.elapsed_time(end_event) / n_runs

#Задание 1

print("1.1 Создание тензоров")
t_random = torch.rand(3, 4)
t_zeros = torch.zeros(2, 3, 4)
t_ones = torch.ones(5, 5)
t_reshaped = torch.arange(16).reshape(4, 4)

print(f"Случайный 3x4:{t_random}")
print(f"Нули 2x3x4 (форма: {t_zeros.shape}):\n{t_zeros}")
print(f"Единицы 5x5:\n{t_ones}\n")
print(f"Числа 0-15 в форме 4x4:\n{t_reshaped}\n")

print("1.2 Операции с тензорами")
torch.manual_seed(42)
A = torch.rand(3, 4)
B = torch.rand(4, 3)
A_T = A.T
AB = torch.matmul(A, B)
A_B_T_elem = A * B.T
sum_A = A.sum()

print(f"A (3x4):\n{A}\n")
print(f"B (4x3):\n{B}\n")
print(f"A.T (4x3):\n{A_T}\n")
print(f"A @ B (3x3):\n{AB}\n")
print(f"A * B.T (поэлементно, 3x4):\n{A_B_T_elem}\n")
print(f"Сумма A: {sum_A.item():.4f}\n")


print("1.3 Индексация и срезы")
T = torch.arange(125).reshape(5, 5, 5)
first_slice = T[0]
last_column = T[:, :, -1]
center_2x2 = T[2, 1:4, 1:4]
even_elements = T[::2, ::2, ::2]

print(f"T[0] (5x5):\n{first_slice}\n")
print(f"T[:, :, -1]:\n{last_column}\n")
print(f"T[2, 1:4, 1:4]:\n{center_2x2}\n")
print(f"T[::2, ::2, ::2] (форма {even_elements.shape}):\n{even_elements}\n")

print("1.4 Работа с формами")
base = torch.arange(24)
shapes = [(2, 12), (3, 8), (4, 6), (2, 3, 4), (2, 2, 2, 3)]
reshaped = [base.reshape(s) for s in shapes]

print(f"Исходный: {base.shape}")
for t in reshaped:
    print({t.shape})

#Задание 2

print("\n2.1 Простые градиенты")
x = torch.tensor(2.0, requires_grad=True)
y = torch.tensor(3.0, requires_grad=True)
z = torch.tensor(4.0, requires_grad=True)

f = x**2 + y**2 + z**2 + 2 * x * y * z
f.backward()

x_grad_ana = 2 * x.item() + 2 * y.item() * z.item()
y_grad_ana = 2 * y.item() + 2 * x.item() * z.item()
z_grad_ana = 2 * z.item() + 2 * x.item() * y.item()

print(f"f(2, 3, 4) = {f.item()}")
print(f"df/dx: autograd = {x.grad.item():.4f}, аналитически = {x_grad_ana:.4f}")
print(f"df/dy: autograd = {y.grad.item():.4f}, аналитически = {y_grad_ana:.4f}")
print(f"df/dz: autograd = {z.grad.item():.4f}, аналитически = {z_grad_ana:.4f}")

print("\n2.2 Градиент MSE")
torch.manual_seed(0)
x = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
y_true = torch.tensor([2.5, 4.0, 6.5, 8.0, 10.5])
w = torch.tensor(1.5, requires_grad=True)
b = torch.tensor(0.5, requires_grad=True)

y_pred = w * x + b
mse = ((y_pred - y_true) ** 2).mean()
mse.backward()

residuals = (w.item() * x.numpy() + b.item()) - y_true.numpy()
n = len(x)
dw_ana = (2 / n) * (residuals * x.numpy()).sum()
db_ana = (2 / n) * residuals.sum()

print(f"MSE = {mse.item():.4f}")
print(f"dMSE/dw: autograd = {w.grad.item():.4f}, аналитически = {dw_ana:.4f}")
print(f"dMSE/db: autograd = {b.grad.item():.4f}, аналитически = {db_ana:.4f}")

print("\n2.3 Цепное правило")
x_val = 1.5
df_dx_ana = torch.cos(torch.tensor(x_val**2 + 1)).item() * 2 * x_val
f_val = torch.sin(torch.tensor(x_val**2 + 1)).item()

print(f"Аналитически:")
print(f"f(1.5) = sin(1.5^2 + 1) = {f_val:.4f}")
print(f"df/dx = cos(x^2 + 1) * 2x = {df_dx_ana:.4f}")

x = torch.tensor(1.5, requires_grad=True)
f = torch.sin(x**2 + 1)
grad_autograd = torch.autograd.grad(f, x)[0]

print(f"\nПроверка через torch.autograd.grad:")
print(f"f(1.5) = {f.item():.4f}")
print(f"df/dx = {grad_autograd.item():.4f}")

#Задание 3

print("\n3.1 Подготовка данных")
tensors = {
    "64x1024x1024": torch.randn(64, 1024, 1024),
    "128x512x512": torch.randn(128, 512, 512),
    "256x256x256": torch.randn(256, 256, 256),
}
for name, t in tensors.items():
    print(f"  {name}: {t.numel()} элементов")

has_cuda = torch.cuda.is_available()#моя видеокарта слишком старая

print("\n3.2-3.3 Сравнение операций (128x512x512)")
A_cpu = torch.randn(128, 512, 512)
B_cpu = torch.randn(128, 512, 512)
A_gpu = A_cpu.cuda() if has_cuda else None
B_gpu = B_cpu.cuda() if has_cuda else None

operations = {
    "Матричное умножение": lambda a, b: torch.matmul(a, b),
    "Поэлементное сложение": lambda a, b: a + b,
    "Поэлементное умножение": lambda a, b: a * b,
    "Транспонирование": lambda a, b: a.transpose(-1, -2).contiguous(),
    "Сумма элементов": lambda a, b: a.sum(),
}

print(f"\n{'Операция':<25} | {'CPU (мс)':>10} | {'GPU (мс)':>10} | {'Ускорение':>10}")
print("-" * 65)

for name, op in operations.items():
    cpu_time = time_cpu(lambda: op(A_cpu, B_cpu))
    if has_cuda:
        gpu_time = time_gpu(lambda: op(A_gpu, B_gpu))
        speedup = cpu_time / gpu_time
        print(f"{name:<25} | {cpu_time:>10.2f} | {gpu_time:>10.2f} | {speedup:>9.1f}x")
    else:
        print(f"{name:<25} | {cpu_time:>10.2f} | {'N/A':>10} | {'N/A':>10}")

if has_cuda:
    transfer_time = time_gpu(lambda: A_cpu.cuda())
    print(f"\nПередача CPU -> GPU: {transfer_time:.2f} мс")
print("\n3.4 Анализ результатов")
print("""
1. Наибольшее ускорение на GPU получает матричное умножение —
   высокая вычислительная плотность, тысячи CUDA-ядер загружены полностью.

2. Транспонирование и сумма элементов могут быть медленнее на GPU из-за
   накладных расходов на синхронизацию памяти и передачи данных.

3. Чем больше матрица, тем выше ускорение. При малых размерах
   CPU часто быстрее из-за отсутствия задержек передачи данных.

4. Передача между CPU и GPU — узкое место (PCI-e ~32 ГБ/с). Важно минимизировать
   количество передач и держать данные на GPU в течение всего вычислительного
   конвейера.
      """)