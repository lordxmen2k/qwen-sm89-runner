"""Authoritative tokenizer diff: Hugging Face tokenizers vs the Rust crate."""
import os
import random
import subprocess
import sys

sys.path.insert(0, os.environ.get('TOKENIZERS_PATH', '/workspace/.pydeps'))
import tokenizers

BIN = sys.argv[1]
MODEL = sys.argv[2]
TOKENIZER_JSON = sys.argv[3]

hf = tokenizers.Tokenizer.from_file(TOKENIZER_JSON)

CASES = [
    "The capital of France is",
    "It's 42 degrees, isn't it?",
    "caf\u00e9 \u65e5\u672c\u8a9e \U0001f680",
    "def fib(n):\n    return n if n < 2 else fib(n-1)+fib(n-2)\n",
    "   leading and trailing   ",
    "line1\n\nline2\n",
    "Qwen3 is a 0.6B model; 100% of layers use RoPE.",
    "  \n  \t mixed \t whitespace \n",
    "\u4f60\u597d\uff0c\u4e16\u754c\uff01",
    "email@example.com and https://example.com/path?q=1",
    "1234567890 3.14159 -17 0x1F",
    "a",
    "",
    "\n",
    " ",
    "    ",
    "\t\t",
    "\r\n\r\n",
    " \n \n ",
    "trailing spaces   ",
    "   ",
    "x   y",
    "x\n\n\ny",
    "don't  can't  I'll  we've  I'm  it'd",
    "A B  C   D    E",
    "1 2  3   4",
    "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n",
    "mixed \u00e9\u00e8\u00ea and \u4e2d\u6587 and \U0001f600\U0001f601",
    "SELECT * FROM t WHERE a = 'x' AND b > 3;",
    "\u0410\u043b\u0435\u043a\u0441\u0435\u0439 \u043f\u0440\u0438\u0432\u0435\u0442",
    "\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35 \u0e04\u0e23\u0e31\u0e1a",
]

random.seed(20261206)
ALPHABET = list("abcXYZ 0123.,;:'\"!?()[]{}<>/\\-_=+*&^%$#@~|\n\t\r") + [
    "\u0060", "\u00e9", "\u00fc", "\u4e2d", "\u6587", "\u3053", "\u0430", "\U0001f600", "\u00a0", "\u2003",
]
for _ in range(200):
    n = random.randint(1, 40)
    CASES.append("".join(random.choice(ALPHABET) for _ in range(n)))


def rust_ids(text):
    out = subprocess.run([BIN, 'tokenize', MODEL, '--', text], capture_output=True, text=True)
    if out.returncode != 0:
        return None, out.stderr.strip()
    for line in out.stdout.splitlines():
        if line.startswith('ids'):
            return [int(x) for x in line.split(':', 1)[1].split()], None
    return None, 'no ids line'


failures = 0
checked = 0
for text in CASES:
    got, err = rust_ids(text)
    if got is None:
        print('ERROR  rust failed on %r: %s' % (text, err))
        failures += 1
        continue
    want = hf.encode(text, add_special_tokens=False).ids
    checked += 1
    if got != want:
        failures += 1
        print('DIFF   %r' % text)
        print('  rust:', got[:30])
        print('  hf  :', want[:30])
        for i, (a, b) in enumerate(zip(got, want)):
            if a != b:
                print('  first divergence at %d: rust %d vs hf %d' % (i, a, b))
                break
        else:
            print('  lengths: rust %d vs hf %d' % (len(got), len(want)))

print()
print('checked  :', checked)
print('failures :', failures)
sys.exit(1 if failures else 0)
