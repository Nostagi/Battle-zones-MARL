{
 "cells": [
  {
   "cell_type": "markdown",
   "id": "68ad0bd0",
   "metadata": {},
   "source": [
    "# MAgent Battle-Zones — Starting Kit\n",
    "\n",
    "This notebook is the official starting kit of the **Battle-Zones** homework.  It\n",
    "\n",
    "1. installs **MAgent2** and the **Battle-Zones** environment,\n",
    "2. runs the **easy** and the **hard** setting,\n",
    "3. trains a simple **IPPO** agent (red team) against a **random** policy (blue team)\n",
    "   with the CTDE paradigm,\n",
    "4. reports the score: **win / draw / loss** and **kill / death** percentages.\n",
    "\n",
    "It runs as-is on Kaggle (*Settings → Accelerator → GPU*, *Internet → On*).\n",
    "The whole homework allows **at most 60 minutes of training on a Kaggle GPU** per\n",
    "notebook; this kit uses `TRAIN_MINUTES = 10` for each setting.\n",
    "\n",
    "| Setting | Zones |\n",
    "|---|---|\n",
    "| `easy` | one fixed layout, identical in training and evaluation |\n",
    "| `hard` | number, position and size of red/green squares drawn uniformly at every episode |\n",
    "\n",
    "* **Red square**: no HP regeneration. **Green square**: 2× HP regeneration (0.2 HP / step).\n",
    "* Everything else (81 vs 81 agents, 21 actions, damage, rewards) is MAgent2 `battle`."
   ]
  },
  {
   "cell_type": "markdown",
   "id": "020bb460",
   "metadata": {},
   "source": [
    "## 1. Installation"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 1,
   "id": "5b1e089d",
   "metadata": {
    "execution": {
     "iopub.execute_input": "2026-11-15T10:26:02.363856Z",
     "iopub.status.busy": "2026-11-15T10:26:02.363114Z",
     "iopub.status.idle": "2026-11-15T10:26:11.970107Z",
     "shell.execute_reply": "2026-11-15T10:26:11.969514Z"
    }
   },
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "installing battle_zones from /mnt/working/work-space/MAgent-battle/battle_zones\n"
     ]
    },
    {
     "data": {
      "text/plain": [
       "CompletedProcess(args=['/mnt/working/miniconda3/envs/mappodg/bin/python3.10', '-m', 'pip', 'install', '-q', '/tmp/battle_zones_src'], returncode=0)"
      ]
     },
     "execution_count": 1,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "import os, sys, shutil, subprocess, glob\n",
    "\n",
    "# (a) MAgent2\n",
    "subprocess.run([sys.executable, \"-m\", \"pip\", \"install\", \"-q\", \"magent2==0.3.4\"], check=True)\n",
    "\n",
    "# (b) the Battle-Zones environment.\n",
    "#     Kaggle: add the course dataset \"battle-zones\" to the notebook (it is mounted under\n",
    "#     /kaggle/input), or set BZ_GIT to the course repository.\n",
    "BZ_GIT = os.environ.get(\"BZ_GIT\", \"\")   # e.g. \"git+https://github.com/<course>/battle_zones.git\"\n",
    "candidates = ([os.path.join(os.environ.get(\"BZ_SRC\", \"/nonexistent\"), \"setup.py\")]\n",
    "              + glob.glob(\"/kaggle/input/*/battle_zones/setup.py\")\n",
    "              + glob.glob(\"/kaggle/input/*/*/battle_zones/setup.py\")\n",
    "              + [\"../battle_zones/setup.py\", \"./battle_zones/setup.py\"])\n",
    "src = next((os.path.dirname(p) for p in candidates if os.path.exists(p)), None)\n",
    "if src is not None:\n",
    "    tmp = \"/tmp/battle_zones_src\"            # /kaggle/input is read-only -> build from a copy\n",
    "    shutil.rmtree(tmp, ignore_errors=True)\n",
    "    shutil.copytree(src, tmp)\n",
    "    target = tmp\n",
    "elif BZ_GIT:\n",
    "    target = BZ_GIT\n",
    "else:\n",
    "    raise FileNotFoundError(\"battle_zones not found: attach the dataset or set BZ_GIT\")\n",
    "print(\"installing battle_zones from\", src or BZ_GIT)\n",
    "subprocess.run([sys.executable, \"-m\", \"pip\", \"install\", \"-q\", target], check=True)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 2,
   "id": "c32a50a6",
   "metadata": {
    "execution": {
     "iopub.execute_input": "2026-11-15T10:26:11.972151Z",
     "iopub.status.busy": "2026-11-15T10:26:11.971941Z",
     "iopub.status.idle": "2026-11-15T10:26:13.700044Z",
     "shell.execute_reply": "2026-11-15T10:26:13.699335Z"
    }
   },
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "battle_zones 1.0.0 | torch 2.14.1+cu130 | device cuda NVIDIA GeForce RTX 4060 Ti\n"
     ]
    }
   ],
   "source": [
    "import json, time, math, random, warnings\n",
    "import numpy as np\n",
    "import torch\n",
    "import torch.nn as nn\n",
    "import torch.nn.functional as F\n",
    "import matplotlib.pyplot as plt\n",
    "from IPython.display import Image, display\n",
    "\n",
    "import battle_zones as bz\n",
    "\n",
    "warnings.filterwarnings(\"ignore\", message=r\".*torch\\.jit.*\", category=FutureWarning)\n",
    "\n",
    "DEVICE = torch.device(\"cuda\" if torch.cuda.is_available() else \"cpu\")\n",
    "OUT_DIR = \"/kaggle/working\" if os.path.isdir(\"/kaggle/working\") else \"./outputs\"\n",
    "os.makedirs(OUT_DIR, exist_ok=True)\n",
    "\n",
    "def seed_everything(seed):\n",
    "    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)\n",
    "    torch.cuda.manual_seed_all(seed)\n",
    "\n",
    "seed_everything(0)\n",
    "print(\"battle_zones\", bz.__version__, \"| torch\", torch.__version__, \"| device\", DEVICE,\n",
    "      torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"\")"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "8d1f92ea",
   "metadata": {},
   "source": [
    "## 2. The environment: easy and hard settings\n",
    "\n",
    "`bz.parallel_env(setting)` returns a PettingZoo **ParallelEnv** (same API as\n",
    "`magent2.environments.battle_v4.parallel_env`).\n",
    "\n",
    "* agents `red_0..red_80`, `blue_0..blue_80`; actions `Discrete(21)`\n",
    "  (13 moves incl. *stay* = 6, 8 attacks);\n",
    "* observation `(13, 13, 7)` = `[obstacle, my_team, my_hp, enemy, enemy_hp, red_zone, green_zone]`;\n",
    "* global state `env.state()` `(45, 45, 7)` = `[obstacle, red, red_hp, blue, blue_hp, red_zone, green_zone]`\n",
    "  (for centralised critics / mixers);\n",
    "* the map is left/right symmetric and **blue observations/actions are mirrored**, so every\n",
    "  agent sees the world as if its army started on the left: one policy can play both sides."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 3,
   "id": "60973474",
   "metadata": {
    "execution": {
     "iopub.execute_input": "2026-11-15T10:26:13.701774Z",
     "iopub.status.busy": "2026-11-15T10:26:13.701573Z",
     "iopub.status.idle": "2026-11-15T10:26:13.986383Z",
     "shell.execute_reply": "2026-11-15T10:26:13.985746Z"
    }
   },
   "outputs": [
    {
     "data": {
      "image/png": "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k0/G+++/3+uYDfFfCIEbb7wRY8eORSKRwNZbb41Zs2Zh9erVG2qhEr9nYpRKJZx//vkYPHgwstksjj76aLz//vvQNA1XXnllnzq6urowY8YMdHR0oL29Haeddlqv+BoWu/1YtmwZjj766F799fjjj/eZv+vOhYMOOgipVKr+83IbEh+j5PpaW6+99hoOPvhgpFIpDB8+HNdff32Iy81HCIErr7wS2267LVKpFA4++GC89tprffJH7dlUTz75JM4++2wMHToU2223Xb08LB/XeOONN/DFL34RgwYNQiKRwF577YVHHnmk1zG1tp5++ml85StfwZAhQ5BOp/GFL3zBN86vSy02+/2tGz8B4NZbb63HgW233RbnnHNOn2dmbUhfNZJHCSGEEBKOuakFEEIIIR8ljjvuOOy88874zne+U/85om9/+9u47LLLMHXqVHzpS1/C8uXLcfPNN+Oggw7CSy+9VP+WwJ133olZs2Zhv/32w4UXXoh3330XRx99NAYNGoTtt98+tO3bbrsNY8eOxdFHHw3TNPHoo4/i7LPPhhAC55xzTq9j33zzTUybNg2zZs3CzJkz8fGPf7xedu211yKZTOIb3/gG3n77bdx8882IxWLQdR2rV6/GlVdeiWeeeQZz587FqFGj6r/Lf8opp2DmzJl49dVXseuuu9bre+655/DWW2/hf/7nfwL1/+Uvf8Guu+6KWCwWeq533303pk+fjsmTJ+O6665DsVjEbbfdhgMOOAAvvfQSRo4ciW9+85v4+Mc/jtmzZ+Nb3/oWRo0ahdGjR+OQQw7Bl770JXz605/GmWeeCQAYPXp0r/o/9alP4emnnw7UcPzxx+PHP/4xfvvb3+K4446rv14sFvHoo49ixowZMAwDH374IQ477DAMGTIE3/jGN9DR0YGlS5dGXrxdvHgxjj/+eJx11lmYPn065syZg+OOOw4LFiyI/CDqIIQQOProo/HnP/8ZZ555Jj7xiU/glVdewQ9/+EO89dZboT/d8sADD6BYLOLLX/4yttpqKzz77LO4+eab8d577+GBBx7odazrupg8eTIOOOAAfP/730cqlaqXPfXUU3jkkUfqY/Xaa6/FkUceiUsuuQS33norzj77bKxevRrXX389Tj/9dPzxj38EUB133/rWt3Dffff1epaKbdt48MEHceyxxwZ+Qvwvf/kLNE3Dnnvu6Vt+9dVXIx6P4+KLL0alUkE8Hvc97rbbbsO5556LAw88EBdddBGWLl2KKVOmoLOzs9diX43vfve70HUdF198Mbq7u3H99dfjpJNOwt/+9jcAwDe/+U10d3fjvffeww9/+EMAQCaT6VXHuHHj8Jvf/Aa5XA5tbW0AgGeffRYHH3wwrrjiCt+F4vVZvXo1Dj/8cEydOhXTpk3D/fffjy9/+cuIx+OhG22e52Hy5MnYZ5998P3vfx8LFy7EDTfcgNGjR+PLX/6y8j2nn3467rvvPjz88MM44ogjQvWFbYoAQCqV6jWeVPzxj3/E/fffj3PPPReDBw/GyJEj8cEHH2Dfffetb3IMGTIE8+fPxxlnnIFcLocLL7wQQHVRftKkSfjnP/+J888/H9tuuy3uvvvu+lgMYsiQIbj77rt7veY4Di666KJeY2ru3Lk47bTTsPfee+Paa6/FBx98gJtuuglPP/10r3wBRPd/1qxZ9XrPP/98LFmyBLfccgteeuklPP3005Fi7sYwY8YM3H///TjllFOw77774sknnwzs76lTp2LUqFG49tpr8eKLL+KnP/0phg4diuuuuw5ANe6Hxe51KRQKmDhxIv7zn//gggsuwLBhw/CLX/xC+S27lStX4nOf+xxOOOEEnHzyydh66603KD5GzfVAdVx/9rOfxTHHHIOpU6fiwQcfxNe//nXstttu+NznPhfoa3d3NxzHCTwGqP484voxY30uvfRSXH/99TjqqKMwefJk/P3vf8fkyZOVG79nn302hgwZgssvv7z+TYwo+RgA/vGPf2D//ffH8OHD8Y1vfAPpdBr3338/pkyZgoceeghf+MIXerV13nnnobOzE1dccQWWLl2KG2+8Eeeeey7uu+8+5fl84hOf6DPPurq68JWvfAVDhw6tv3bllVfiqquuwiGHHIIvf/nLePPNN3Hbbbfhueee6zMnovRVo3mUEEIIIRGQhBBCCGmYK664QgKQ06ZN6/X60qVLpWEY8tvf/nav11955RVpmmb9ddu25dChQ+Uee+whK5VK/bjZs2dLAHL8+PGhGorFYp/XJk+eLHfcccder40YMUICkAsWLOj1+qJFiyQAueuuu0rbtuuvT5s2TWqaJj/3uc/1Ov4zn/mMHDFiRP3fXV1dMpFIyK9//eu9jjv//PNlOp2W+Xw+UP92220njz322D6vz5kzRwKQS5YskVJK2dPTIzs6OuTMmTN7Hfff//5Xtre393q99t7nnnuu17HpdFpOnz5dqeXMM8+UyWQyUK8QQg4fPryP5vvvv18CkH/605+klFI+/PDDvhqiUOurhx56qP5ad3e33GabbeSee+5Zf63Wd4sWLer1Xr9zHD9+fK/xdPfdd0td1+VTTz3V67jbb79dApBPP/10oEa/cXfttddKTdPksmXL6q9Nnz5dApDf+MY3+hwPQFqWVe9jKaW84447JAA5bNgwmcvl6q9feumlvcaDlNWxuM8++/Sq81e/+lUfT/w4+eST5VZbbdXn9ZqnO+64Y59zXN/vSqUit9pqK7n33ntLx3Hqx82dO7fP/K299xOf+ESvuX7TTTdJAPKVV16pv3bEEUf0mmPr84tf/EICkH/729/61H/FFVcEnreU1bEAQN5www311yqVitxjjz3k0KFD63FgyZIlEoCcM2dO/bhaf37rW9/qVeeee+4px40bV/937b3f+973pOM48vjjj5fJZFI+/vjjofqkXDsHwv6inC8Aqeu6/Mc//tHr9TPOOENus802csWKFb1eP+GEE2R7e3u9/2+88UYJQN5///31YwqFgtxpp50ijbX1Ofvss6VhGPKPf/yjlHJtHth1111lqVSqH/fYY49JAPLyyy+vvxbV/6eeekoCkPPmzet13IIFC3xfj4LfeKjlwBovvPCCBCAvvPDCXu+dMWNGn/6qvff000/vdewXvvCFPnMzLHavyw033CAByF//+tf110qlkhwzZkyf/qrNhdtvv71XHVHjY9Rcv25bP//5z+uvVSoVOWzYMN8cuD6194f9hfn03//+V5qmKadMmdLr9SuvvLLP+2u59IADDpCu69Zf35B8PGnSJLnbbrvJcrlcf00IIffbbz+5884792nrkEMOkUKI+usXXXSRNAxDdnV1hXq0bv1HHnmkzGQy9Xn/4Ycfyng8Lg877DDpeV792FtuuUUCkD/72c/qr0Xtq0bzKCGEEELC4c9JEUIIIU3krLPO6vXvX/3qVxBCYOrUqVixYkX9b9iwYdh5553rnwh9/vnn8eGHH+Kss87q9ancGTNmRH7IdTKZrP9/d3c3VqxYgfHjx+Pdd99Fd3d3r2NHjRql/HmnU089tdenEPfZZx9IKft8KnufffbBv/71L7iuCwBob2/H5z//edx77731b6F4nof77ruv/vMrQaxcuRKdnZ2h5/n73/8eXV1dmDZtWi9PDcPAPvvs05RnWXR2dqJUKgX+JrqmaTjuuOPwu9/9Dvl8vv76fffdh+HDh9d/Tqz26dvHHnss0qdn12fbbbft9QnVtrY2nHrqqXjppZfw3//+d4PrW58HHngAn/jEJzBmzJhefk6cOBEAQv1cd9wVCgWsWLEC++23H6SUeOmll/ocr/qE/qRJk3r93Mc+++wDADj22GORzWb7vP7uu+/WXzv11FPxt7/9rddDrufNm4ftt98e48ePD9QfNu6mT5/e6xz9eP7557Fy5UrMnDkTprn2i84nnXSSsu7TTjut11w/8MAD+5xXGLW61/3pqAkTJkBKGelbGED1WQazZs2q/zsej2PWrFn48MMP8cILL4S+f/2Yd+CBB/qeg23bOO644/DYY4/hd7/7HQ477LBI+ubNm4ff//73oX+nnnpqpPrGjx+PXXbZpf5vKSUeeughHHXUUZBS9poDkydPRnd3N1588UUAwO9+9ztss802+OIXv1h/fyqVqn8rYEP4+c9/jltvvRXXX399/YHytTxw9tln9/r20BFHHIExY8bgt7/9bZ96wvx/4IEH0N7ejkMPPbTXuY0bNw6ZTKbfnv1T+5mus88+u9fr5513nvI9fueycuVK5HK5jdYwfPhwHH300fXXEokEZs6c6Xu8ZVk47bTTer0WNT5GzfU1MpkMTj755Pq/4/E4Pv3pT0ea/zfccEOkOXHJJZcE1vOHP/wBrutuUB/NnDmz17NxoubjVatW4Y9//COmTp2Knp6e+nErV67E5MmTsXjx4j4/mXbmmWf2+omyAw88EJ7nYdmyZaEe1bj66qvx2GOPYe7cufV5v3DhQti2jQsvvLDXc41mzpyJtra2PvMsSl81mkcJIYQQEg5/TooQQghpIqNGjer178WLF0NKiZ133tn3+NpmQe2mfP3jYrEYdtxxx0htP/3007jiiivw17/+tc/ie3d3d6/NkPV1rssOO+zQ69+1963/k1bt7e0QQqC7uxtbbbUVgOpi8n333YennnoKBx10EBYuXIgPPvgAp5xySqRzqG1+BLF48WIAqC8OrE/tZ3UaoaZj/d94X5/jjz8eN954Ix555BGceOKJyOfz+N3vfodZs2bV3zt+/Hgce+yxuOqqq/DDH/4QEyZMwJQpU3DiiSfCsqxQLTvttFMfHR/72McAVH9nf9iwYRtzinUWL16M119/HUOGDPEtrz0cXcU///lPXH755XjkkUf6/Mb++ptnpmn6/rQSsGHjDkCvto4//nhceOGFmDdvHi6//HJ0d3fjsccew0UXXRTah0DwuAuaKzVq83ennXbq9bppmn1+h73G+udb25DYkOcURB2nQWy77bZ9NhjXHV/77ruv8r2JRKLPuOns7PQ9h2uvvRb5fB7z58/3fUaIiv333z/ysVFYvz+XL1+Orq4uzJ49G7Nnz/Z9T20OLFu2zHc+rvtzfFF4+eWXcdZZZ2HatGn4yle+Un+9No786hszZgz+/Oc/93otiv+LFy9Gd3d3r5/SWZew+b2xLFu2DLqu9/F7/TmyLkFzYmPi+rJlyzB69Og+/aXSMHz48D4/Fxc1PkbN9TW22267Pro6Ozvxf//3f+oTWsO4ceNCj4mCKm4NGjRIufnqd40DhOfjt99+G1JKXHbZZbjssst8j/3www8xfPjw+r8bjZELFizAVVddhUsvvRTHHnts/XXVPIvH49hxxx37bJJE6atG8yghhBBCwuEmBiGEENJE1v/EthACmqZh/vz5vT69WCPs96qj8s4772DSpEkYM2YMfvCDH2D77bdHPB7H7373O/zwhz+EECJQ57r46Qx6fd0F4MmTJ2PrrbfGPffcg4MOOgj33HMPhg0b1uehyX5stdVWkRYnaudy9913+y7gr/tJ+I1l9erVSKVSoZ/A33fffTFy5Ejcf//9OPHEE/Hoo4+iVCrh+OOPrx+jaRoefPBBPPPMM3j00Ufx+OOP4/TTT8cNN9yAZ555pmljYH1UC9ue5/XqSyEEdtttN/zgBz/wPT7oeSye5+HQQw/FqlWr8PWvfx1jxoxBOp3G+++/jxkzZvQZd5Zl9frk67o0Mu46Oztx5JFH1jcxHnzwQVQqlV6fnlURNu7CxsDGEuW8wqjpHjx4cFM0bSiqc/Bj8uTJWLBgAa6//npMmDAh8Dkl67J8+fJIz8TIZDKR5pJfjAaAk08+GdOnT/d9z+677x5BaTRWr16NY489Fh/72Mfw05/+tKG6ovgvhMDQoUMxb94833LVouumoBlzohH85nrU+Lihub6Rc121ahVs2w49LplMRv4mZ1RU8ycsH9eOu/jii5XfAl1/M6URj5YsWYKTTjoJhx56KK655prQ44OIoqORPEoIIYSQaHATgxBCCOlHRo8eDSklRo0aVf90sx8jRowAUP0037qfaHQcB0uWLMEnP/nJwHYeffRRVCoVPPLII70+vTjQP2FgGAZOPPFEzJ07F9dddx1+/etf9/n5CRVjxozBkiVLQo+rPch16NChkTZH/Aj75PqSJUvwiU98IlJdU6dOxU033YRcLof77rsPI0eO9P30+r777ot9990X3/72t/GLX/wCJ510En75y1/iS1/6UmD9tU+wrqv5rbfeAgDlp/yB6sJ+V1dXn9eXLVvW69s9o0ePxt///ndMmjRpgz/R/8orr+Ctt97CXXfd1evnfH7/+99vUD3N4NRTT8XnP/95PPfcc5g3bx723HNPjB07NvR9Y8aMwbx58/p8W2lDqM3ft99+u/7TQED1QeZLly7d6EXwKONU1/XA2BLGv//9bxQKhV7fxogyvjaUfffdF2eddRaOPPJIHHfccXj44YcjbTjuvffekX4+JuqDzNdnyJAhyGaz8DwvNJ6MGDECr776ap/5+Oabb0ZqSwiBk046CV1dXVi4cGGfB5HXxtGbb77Z55Ptb775Zr18Qxg9ejQWLlyI/fffv9825PwYMWIEhBBYsmRJr28nvP322w3VuyExasSIEXjttdf69NeGaIgaH6Pm+mZwzDHH4Mknnww9bvr06Zg7d66yfN24te43LFauXBn52w5R83Et58RisY3O21EplUo45phj0NHRgXvvvbfPxvm682zdXGjbNpYsWbJR+hrJo4QQQgiJBp+JQQghhPQjxxxzDAzDwFVXXdXn04NSSqxcuRIAsNdee2HIkCG4/fbbe33Ccu7cub4L0etT2yRYt43u7m7MmTOnCWexYZxyyilYvXo1Zs2ahXw+H+nT8ADwmc98Bq+++ioqlUrgcZMnT0ZbWxu+853v+D5jYvny5aFtpdPpQF9ffPFF7LfffqH1ANWfMqpUKrjrrruwYMECTJ06tVf56tWr+/T9HnvsAQCh5wpUF5kffvjh+r9zuRx+/vOfY4899gj8KanRo0fjmWee6TWeHnvsMfzrX//qddzUqVPx/vvv4yc/+UmfOkqlEgqFgrINv3EnpcRNN90Uel7N5nOf+xwGDx6M6667Dk8++eQGjTspZaTnP6jYa6+9sNVWW+EnP/lJ/RkxQPV5Dhvy81Drk06n+/wk17q88MILGDt2bEOftnZdF3fccUf937Zt44477sCQIUOa9rM1NQ455BD88pe/xIIFC3DKKaf0+aaOH81+Jsb6GIaBY489Fg899BBeffXVPuXrxpPDDz8c//73v/Hggw/WXysWi8qfoVqfq666Co8//jjuvfde358p22uvvTB06FDcfvvtvWLD/Pnz8frrr+OII47YkFMDUJ3fnufh6quv7lPmum6k/LIx1D5tf+utt/Z6/eabb26o3rDYvb6G999/H4888kj9tXK57BvrVESNj1FzfTNo1jMxJk2aBNM0cdttt/V6/ZZbbomsJWo+Hjp0KCZMmIA77rgD//nPf5THNYOzzjoLb731Fh5++GHfn8U65JBDEI/H8aMf/ahXX915553o7u7e6Hm2sXmUEEIIIdHgNzEIIYSQfmT06NG45pprcOmll2Lp0qWYMmUKstkslixZgocffhhnnnkmLr74YsRiMVxzzTWYNWsWJk6ciOOPPx5LlizBnDlzIj0T47DDDkM8HsdRRx1V3zz4yU9+gqFDh/ouGPQne+65J3bdddf6gy4/9alPRXrf5z//eVx99dV48sknAx/629bWhttuuw2nnHIKPvWpT+GEE07AkCFD8M9//hO//e1vsf/++4cuwowbNw4LFy7ED37wA2y77bYYNWpU/YHRL7zwAlatWoXPf/7zkXR/6lOfwk477YRvfvObqFQqvX5KCgDuuusu3HrrrfjCF76A0aNHo6enBz/5yU/Q1taGww8/PLT+j33sYzjjjDPw3HPPYeutt8bPfvYzfPDBB6EbVF/60pfw4IMP4rOf/SymTp2Kd955B/fcc0/9k7M1TjnlFNx///0466yzsGjRIuy///7wPA9vvPEG7r//fjz++OPYa6+9fNsYM2YMRo8ejYsvvhjvv/8+2tra8NBDDzW0cL+xxGIxnHDCCbjllltgGAamTZsW6X0HHHAAttpqKyxcuFD5u+5hxONxXHnllTjvvPMwceJETJ06FUuXLsXcuXN9f5M/KuPGjcN9992Hr3zlK9h7772RyWRw1FFHAah+S+vJJ5/s81DeJ554AgcffHDkbyZsu+22uO6667B06VJ87GMfw3333YeXX34Zs2fP7vM7/s1gypQpmDNnDk499VS0tbX12kDxo9nPxPDju9/9LhYtWoR99tkHM2fOxC677IJVq1bhxRdfxMKFC7Fq1SoA1Qf/3nLLLTj11FPxwgsvYJtttsHdd9/d5xsVfrzyyiu4+uqrcdBBB+HDDz/EPffc06v85JNPRiwWw3XXXYfTTjsN48ePx7Rp0/DBBx/gpptuwsiRI3HRRRdt8LmNHz8es2bNwrXXXouXX34Zhx12GGKxGBYvXowHHngAN910U/1B5XPnzsVpp52GOXPmYMaMGRvc1rqMGzcOxx57LG688UasXLkS++67L5588sn6t3wamROq2L0+s2bNwi233IJp06bhggsuwDbbbIN58+bVf8osioao8TFqrm8Gzdpc3HrrrXHBBRfghhtuwNFHH43Pfvaz+Pvf/4758+dj8ODBkfzZkHz84x//GAcccAB22203zJw5EzvuuCM++OAD/PWvf8V7772Hv//97w2f029/+1v8/Oc/x7HHHov/+7//6/XcikwmgylTpmDIkCG49NJLcdVVV+Gzn/0sjj76aLz55pu49dZbsffee0feAF+XRvIoIYQQQiIiCSGEENIwV1xxhQQgly9f7lv+0EMPyQMOOECm02mZTqflmDFj5DnnnCPffPPNXsfdeuutctSoUdKyLLnXXnvJP/3pT3L8+PFy/PjxoRoeeeQRufvuu8tEIiFHjhwpr7vuOvmzn/1MApBLliypHzdixAh5xBFH9Hn/okWLJAD5wAMP9Hp9zpw5EoB87rnnIp/z9ddfLwHI73znO6G612X33XeXZ5xxhm/7655DTe/kyZNle3u7TCQScvTo0XLGjBny+eefD9X+xhtvyIMOOkgmk0kJQE6fPr1e9vWvf13usMMOUggRWfc3v/lNCUDutNNOfcpefPFFOW3aNLnDDjtIy7Lk0KFD5ZFHHtlLp4paXz3++ONy9913l5ZlyTFjxvTpo1rfLVq0qNfrN9xwgxw+fLi0LEvuv//+8vnnn/cdT7Zty+uuu06OHTtWWpYlOzs75bhx4+RVV10lu7u7AzW+9tpr8pBDDpGZTEYOHjxYzpw5U/7973+XAOScOXPqx02fPl2m02nfOgDIc845p9drS5YskQDk9773Pd9zXd8DKaV89tlnJQB52GGHBWpen/PPP79P3wW1o/L7Rz/6kRwxYoS0LEt++tOflk8//bQcN26c/OxnPxtab+181/Usn8/LE088UXZ0dEgAcsSIEfWy+fPnSwBy8eLFvep59NFHJQB5++23h573+PHj5dixY+Xzzz8vP/OZz8hEIiFHjBghb7nlllBtqv6sxYX137t+P956660SgLz44otDdTYLv3FW44MPPpDnnHOO3H777WUsFpPDhg2TkyZNkrNnz+513LJly+TRRx8tU6mUHDx4sLzgggvkggULfMfDutT6XfW3Lvfdd5/cc889pWVZctCgQfKkk06S7733Xq9jovpfY/bs2XLcuHEymUzKbDYrd9ttN3nJJZfIf//73/Vjbr75ZglALliwQHkeUvqPB792C4WCPOecc+SgQYNkJpORU6ZMkW+++aYEIL/73e/2ee/6ucQv9gfFbj/effddecQRR8hkMimHDBkiv/rVr8qHHnpIApDPPPNM/bjaXPBjQ+JjlFyvamv69Om95vhA4LquvOyyy+SwYcNkMpmUEydOlK+//rrcaqut5FlnnVU/TpVLa0TJx1JK+c4778hTTz1VDhs2TMZiMTl8+HB55JFHygcffDC0LVXcXZfae/3+1vf2lltukWPGjJGxWExuvfXW8stf/rJcvXp1r2M2pK8ayaOEEEIICUeTcoCelEYIIYSQLYabbroJF110EZYuXdrrGR1h3H333TjnnHPwz3/+Ex0dHf0nUEGlUsHIkSPxjW98AxdccMGAt08a4+9//zv22GMP/PznP8cpp5wS+X3vvvsuxowZg/nz52PSpElN0yOEwJAhQ3DMMcds0E/YRGHKlCnQNK3XT40BwCWXXIJ7770Xb7/9NizLCqxjwoQJWLFihe/PKJEtj9o3iJ599tl+a+Pll1/GnnvuiXvuuQcnnXRSv7UTxI033oiLLroI7733HoYPH75JNLQyXV1d6OzsxDXXXINvfvObm1oOIYQQQggAPhODEEIIIU1GSok777wT48eP36ANDAA46aSTsMMOO+DHP/5xP6kLZs6cOYjFYjjrrLM2SfukMX7yk58gk8ngmGOO2aD37bjjjjjjjDPw3e9+d6PbLpfLfX4L/+c//zlWrVqFCRMmbHS9frz++ut47LHHfJ9zsGjRIlx22WWhGxiErIuUEk888QSuueaaptVZKpX6vHbjjTdC13UcdNBBTWtnQzSUy2Xccccd2HnnnbmBAXUfAWh63CKEEEIIaQQ+E4MQQgghTaFQKOCRRx7BokWL8Morr+A3v/nNBteh6/om/VT4WWedxQ2MzZBHH30Ur732GmbPno1zzz0X6XR6g+tY/+G2G8ozzzyDiy66CMcddxy22morvPjii7jzzjux66674rjjjmuo7vX5xCc+0esB4uvy3HPPNbUtsmWgaRo+/PDDptZ5/fXX44UXXsDBBx8M0zQxf/58zJ8/H2eeeSa23377pral4phjjsEOO+yAPfbYA93d3bjnnnvwxhtvYN68eQPSfqtz3333Ye7cuTj88MORyWTw5z//Gffeey8OO+ywAXkeDSGEEEJIVPhNDELW49lnn0U8HseyZct6vf69730PO+64IwzDwB577AEAGDlyZMMPPtwYJkyY0OvTUa+99hpM0+TPQRBCNinLly/HiSeeiAceeAD/7//9Pxx99NEAgCuvvBKapmHFihWbTNsTTzwBTdPwxBNPbDINzWJT5Z5W5rzzzsOVV16Jww8/HFddddUm0TBy5Ehsv/32+NGPfoTzzjsPv/nNb3DqqafiD3/4A+Lx+CbRRMimZL/99sOqVatw9dVX46tf/SreeustXHnllaHftGtmzpg8eTKefvppfO1rX8NVV10Fy7Lwy1/+EieeeGLg+7aUnLH77rvDNE1cf/31uPDCC/HUU0/hggsuwEMPPTSwIgkhZCPgPUZz4T0GaXX4TQxC1uOb3/wmpk2bhhEjRtRf+9///V9ccsklOPnkk3HllVdi8ODBm1BhX3bZZRccccQRuPzyy/GrX/1qU8shhGyhjBw5ss/P6ZDWplKp4PLLL8fdd9+N1atXY/fdd8c111yDQw89dFNL2yCWLl26qSVg5MiReOSRRza1jA3io3DDTVqXQw89dJPHkgsvvBAXXnjhJtXQynzqU5/CwoULIx2bz+fxve99D3/729/w7LPPYvXq1ZgzZw4XvAghhPTiueeew1133YVFixZh6dKl2GqrrbDvvvvimmuuwcc+9rFNLY9sxnATg5B1ePnll7Fw4UL85S9/6fX6H//4R+i6jjvvvLPXpynffPNN6HprfKHprLPOwuGHH4533nkHo0eP3tRyCCGEbAbMmDEDDz74IC688ELsvPPO9Z8VWbRoEQ444IBNLY8QQkiLsGLFCnzrW9/CDjvsgE9+8pPcBCWEEOLLddddh6effhrHHXccdt99d/z3v//FLbfcgk996lN45plnsOuuu25qiWQzpTVWXwlpEebMmYMddtgB++67b6/XP/zwQySTyT4/B2FZFmKx2EBKVHLIIYegs7MTd91116aWQgghA46U0vcBpUTNs88+i1/+8pe49tpr8b3vfQ9nnnkm/vjHP2LEiBG45JJLNrU8QgjpN5gzNpxtttkG//nPf7Bs2TJ873vf29RyCCFkQGC+2HC+8pWvYNmyZfjRj36EL33pS/if//kfPPXUU3BdF9/97nc3tTyyGcNNDNKvvP/++zj99NOx9dZbw7IsjB07Fj/72c96HWPbNi6//HKMGzcO7e3tSKfTOPDAA7Fo0aI+9f3yl7/EuHHjkM1m0dbWht122w033XQTAODdd9+Fpmn44Q9/2Od9f/nLX6BpGu69995Avb/+9a8xceJEaJpWf03TNMyZMweFQgGapkHTNMydOxdA798MlFLi4IMPxpAhQ3o9GNG2bey2224YPXo0CoVC/fV77rkH48aNQzKZxKBBg3DCCSfgX//6Vx9Ns2fPxujRo5FMJvHpT38aTz31lK/2WCyGCRMmbNSDdAkhZCDo6urCjBkz0NHRgfb2dpx22mkoFou9jpkzZw4mTpyIoUOHwrIs7LLLLr4PXB45ciSOPPJIPP7449hrr72QTCZxxx13AADee+89TJkyBel0GkOHDsVFF12ESqXSkPag/LPu+V144YXYfvvtYVkWdtppJ1x33XUQQvQ6TgiBG2+8EWPHjkUikcDWW2+NWbNmYfXq1b2Ok1LimmuuwXbbbYdUKoWDDz4Y//jHPxo6j3V58MEHYRgGzjzzzPpriUQCZ5xxBv7617/65iRCCBkomDOqtErOsCwLw4YNa1p9hBDSLJgvqrRKvthvv/36fAB45513xtixY/H66683rR2y5cGfkyL9xgcffIB9990Xmqbh3HPPxZAhQzB//nycccYZyOVy9d+nzeVy+OlPf4pp06Zh5syZ6OnpwZ133onJkyfj2WefrT9E+/e//z2mTZuGSZMm4brrrgMAvP7663j66adxwQUXYMcdd8T++++PefPm4aKLLuqlZd68echms/j85z+v1Pv+++/jn//8Jz71qU/1ev3uu+/G7Nmz8eyzz+KnP/0pgGpQXh9N0/Czn/0Mu+++O84666z6symuuOIK/OMf/8ATTzyBdDoNAPj2t7+Nyy67DFOnTsWXvvQlLF++HDfffDMOOuggvPTSS+jo6AAA3HnnnZg1axb2228/XHjhhXj33Xdx9NFHY9CgQdh+++37aBg3bhx+85vfIJfLoa2tLaSHCCFkYJk6dSpGjRqFa6+9Fi+++CJ++tOfYujQofWYDgC33XYbxo4di6OPPhqmaeLRRx/F2WefDSEEzjnnnF71vfnmm5g2bRpmzZqFmTNn4uMf/zhKpRImTZqEf/7znzj//POx7bbb4u6778Yf//jHjdYdln8AoFgsYvz48Xj//fcxa9Ys7LDDDvjLX/6CSy+9FP/5z39w44031uubNWsW5s6di9NOOw3nn38+lixZgltuuQUvvfQSnn766fo3/C6//HJcc801OPzww3H44YfjxRdfxGGHHQbbtnvpE0Jg1apVkc6lvb29Xv9LL72Ej33sY33yxac//WkA1Z9Y9Ms1hBAyEDBnVGmVnEEIIa0K80WVVs4XUkp88MEHGDt27IZYREhvJCH9xBlnnCG32WYbuWLFil6vn3DCCbK9vV0Wi0UppZSu68pKpdLrmNWrV8utt95ann766fXXLrjgAtnW1iZd11W2eccdd0gA8vXXX6+/Ztu2HDx4sJw+fXqg3oULF0oA8tFHH+1TNn36dJlOp/u8PmLEiD711jTcc8898plnnpGGYcgLL7ywXr506VJpGIb89re/3et9r7zyijRNs/66bdty6NChco899ujlz+zZsyUAOX78+D56fvGLX0gA8m9/+1vguRJCyEByxRVXSAC9YrqUUn7hC1+QW221Va/XarlhXSZPnix33HHHXq+NGDFCApALFizo9fqNN94oAcj777+//lqhUJA77bSTBCAXLVq0wfqj5J+rr75aptNp+dZbb/V6/Rvf+IY0DEP+85//lFJK+dRTT0kAct68eb2OW7BgQa/XP/zwQxmPx+URRxwhhRD14/7f//t/EkCv3LNkyRIJINLfuuc/duxYOXHixD7n8o9//EMCkLfffntkjwghpFkwZ7RmzliX5557TgKQc+bM2QBnCCGkuTBftH6+qHH33XdLAPLOO++MYg0hvvDnpEi/IKXEQw89hKOOOgpSSqxYsaL+N3nyZHR3d+PFF18EABiGUf+qWW2n13Vd7LXXXvVjAKCjowOFQgG///3vle1OnToViUQC8+bNq7/2+OOPY8WKFTj55JMDNa9cuRIA0NnZudHnDQBnnnkmJk+ejPPOOw+nnHIKRo8eje985zv18l/96lcQQmDq1Km9fBk2bBh23nnn+s9oPf/88/jwww9x1lln9foq3owZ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",
      "text/plain": [
       "<Figure size 1600x440 with 4 Axes>"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "obs (13, 13, 7) | state (45, 45, 7) | action space Discrete(21) | #agents 162\n"
     ]
    }
   ],
   "source": [
    "fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))\n",
    "env = bz.parallel_env(\"easy\")\n",
    "env.reset(seed=0)\n",
    "axes[0].imshow(bz.render_state(env.state())); axes[0].set_title(\"easy (fixed)\")\n",
    "env = bz.parallel_env(\"hard\")\n",
    "for k, ax in enumerate(axes[1:]):\n",
    "    env.reset(seed=k)\n",
    "    ax.imshow(bz.render_state(env.state())); ax.set_title(f\"hard, seed={k}\")\n",
    "for ax in axes: ax.axis(\"off\")\n",
    "plt.suptitle(\"red army (left) vs blue army (right); pink = red zone, light green = green zone\")\n",
    "plt.tight_layout(); plt.show()\n",
    "\n",
    "obs, _ = env.reset(seed=0)\n",
    "print(\"obs\", obs[\"red_0\"].shape, \"| state\", env.state().shape,\n",
    "      \"| action space\", env.action_space(\"red_0\"), \"| #agents\", len(env.agents))"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 4,
   "id": "8604706b",
   "metadata": {
    "execution": {
     "iopub.execute_input": "2026-11-15T10:26:13.988064Z",
     "iopub.status.busy": "2026-11-15T10:26:13.987904Z",
     "iopub.status.idle": "2026-11-15T10:26:15.755278Z",
     "shell.execute_reply": "2026-11-15T10:26:15.754472Z"
    }
   },
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "easy  {'red_alive': 79, 'blue_alive': 81, 'red_kills': 0, 'red_deaths': 2, 'blue_kills': 2, 'blue_deaths': 0, 'n_red': 81, 'n_blue': 81, 'frames': 500, 'winner': 'blue'} | 573 steps/s\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "hard  {'red_alive': 79, 'blue_alive': 78, 'red_kills': 3, 'red_deaths': 2, 'blue_kills': 2, 'blue_deaths': 3, 'n_red': 81, 'n_blue': 81, 'frames': 500, 'winner': 'red'} | 574 steps/s\n"
     ]
    }
   ],
   "source": [
    "# (c) one random-vs-random episode in each setting\n",
    "for setting in [\"easy\", \"hard\"]:\n",
    "    env = bz.parallel_env(setting, max_cycles=500)\n",
    "    obs, _ = env.reset(seed=1)\n",
    "    t0 = time.time()\n",
    "    while env.agents:\n",
    "        obs, rew, term, trunc, info = env.step({a: env.action_space(a).sample() for a in env.agents})\n",
    "    print(f\"{setting:5s}\", env.get_stats(), f\"| {env.frames / (time.time() - t0):.0f} steps/s\")"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "729fbe25",
   "metadata": {},
   "source": [
    "## 3. Policy interface (used for evaluation and in Subtask B)\n",
    "\n",
    "A **policy** maps a batch of observations `(N, 13, 13, 7)` (float32) of one team to\n",
    "`N` integer actions.  Trained policies are exported as **TorchScript** modules\n",
    "`obs -> logits (N, 21)`; the baselines of Subtask B use the same format and are loaded\n",
    "with `load_policy(path)`."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 5,
   "id": "a9165e50",
   "metadata": {
    "execution": {
     "iopub.execute_input": "2026-11-15T10:26:15.756970Z",
     "iopub.status.busy": "2026-11-15T10:26:15.756811Z",
     "iopub.status.idle": "2026-11-15T10:26:15.763278Z",
     "shell.execute_reply": "2026-11-15T10:26:15.762579Z"
    }
   },
   "outputs": [],
   "source": [
    "class Policy:\n",
    "    def act(self, obs: np.ndarray) -> np.ndarray:\n",
    "        raise NotImplementedError\n",
    "\n",
    "class RandomPolicy(Policy):\n",
    "    def __init__(self, n_actions=bz.N_ACTIONS, seed=None):\n",
    "        self.n, self.rng = n_actions, np.random.default_rng(seed)\n",
    "    def act(self, obs):\n",
    "        return self.rng.integers(0, self.n, size=len(obs))\n",
    "\n",
    "class TorchPolicy(Policy):\n",
    "    # wraps any module obs (N,13,13,7) -> logits (N,21)\n",
    "    def __init__(self, module, device=DEVICE, deterministic=False):\n",
    "        self.m, self.device, self.det = module.to(device).eval(), device, deterministic\n",
    "    @torch.no_grad()\n",
    "    def act(self, obs):\n",
    "        if len(obs) == 0:\n",
    "            return np.zeros(0, dtype=np.int64)\n",
    "        logits = self.m(torch.as_tensor(obs, dtype=torch.float32, device=self.device))\n",
    "        if isinstance(logits, (tuple, list)):\n",
    "            logits = logits[0]\n",
    "        a = logits.argmax(-1) if self.det else torch.distributions.Categorical(logits=logits).sample()\n",
    "        return a.cpu().numpy()\n",
    "\n",
    "def load_policy(path, **kw) -> TorchPolicy:\n",
    "    return TorchPolicy(torch.jit.load(path, map_location=DEVICE), **kw)\n",
    "\n",
    "def team_names(env, team):\n",
    "    return [a for a in env.possible_agents if a.startswith(team)]\n",
    "\n",
    "def stack_obs(obs_dict, names, live, shape=(13, 13, 7)):\n",
    "    # dict -> (N, 13, 13, 7) array + alive mask over a fixed list of agent slots\n",
    "    x = np.zeros((len(names),) + shape, dtype=np.float32)\n",
    "    m = np.zeros(len(names), dtype=np.float32)\n",
    "    for i, n in enumerate(names):\n",
    "        if n in live:\n",
    "            x[i] = obs_dict[n]; m[i] = 1.0\n",
    "    return x, m"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "e6c20c7a",
   "metadata": {},
   "source": [
    "## 4. Evaluation: win / draw / loss and kill / death\n",
    "\n",
    "An episode ends when one army is eliminated or after `max_cycles = 500` steps.  The team\n",
    "with more surviving agents **wins** (equal → **draw**).\n",
    "\n",
    "* **kill %**  = enemies killed / enemy army size × 100\n",
    "* **death %** = own agents lost / own army size × 100\n",
    "* **K/D** = total kills / max(1, total deaths)\n",
    "\n",
    "Evaluation episodes use fixed seeds, so the hard-setting layouts are the same for everybody."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 6,
   "id": "6ee4da45",
   "metadata": {
    "execution": {
     "iopub.execute_input": "2026-11-15T10:26:15.764895Z",
     "iopub.status.busy": "2026-11-15T10:26:15.764746Z",
     "iopub.status.idle": "2026-11-15T10:26:23.744478Z",
     "shell.execute_reply": "2026-11-15T10:26:23.743847Z"
    }
   },
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "random vs random [easy] win  40.0% | draw   0.0% | loss  60.0% | kill   1.0% | death   1.0% | K/D 1.00 | len 500\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "random vs random [hard] win  60.0% | draw   0.0% | loss  40.0% | kill   2.7% | death   2.5% | K/D 1.10 | len 500\n"
     ]
    }
   ],
   "source": [
    "EVAL_SEED = 2026_12_16\n",
    "\n",
    "def run_episode(env, red_policy, blue_policy, seed, record=False):\n",
    "    obs, _ = env.reset(seed=seed)\n",
    "    R, B = team_names(env, \"red\"), team_names(env, \"blue\")\n",
    "    frames = [bz.render_state(env.state(), cell=6)] if record else None\n",
    "    while env.agents:\n",
    "        live = set(env.agents)\n",
    "        xr, mr = stack_obs(obs, R, live); xb, mb = stack_obs(obs, B, live)\n",
    "        ar, ab = red_policy.act(xr), blue_policy.act(xb)\n",
    "        actions = {n: int(a) for n, a, m in zip(R, ar, mr) if m}\n",
    "        actions.update({n: int(a) for n, a, m in zip(B, ab, mb) if m})\n",
    "        obs, *_ = env.step(actions)\n",
    "        if record:\n",
    "            frames.append(bz.render_state(env.state(), cell=6))\n",
    "    return env.get_stats(), frames\n",
    "\n",
    "def evaluate(red_policy, blue_policy, setting, n_episodes=20, seed=EVAL_SEED, max_cycles=500):\n",
    "    env = bz.parallel_env(setting, max_cycles=max_cycles)\n",
    "    eps = [run_episode(env, red_policy, blue_policy, seed + k)[0] for k in range(n_episodes)]\n",
    "    n_red, n_blue = eps[0][\"n_red\"], eps[0][\"n_blue\"]\n",
    "    kills = sum(e[\"red_kills\"] for e in eps); deaths = sum(e[\"red_deaths\"] for e in eps)\n",
    "    return dict(\n",
    "        setting=setting, episodes=n_episodes,\n",
    "        win=np.mean([e[\"winner\"] == \"red\" for e in eps]),\n",
    "        draw=np.mean([e[\"winner\"] == \"draw\" for e in eps]),\n",
    "        loss=np.mean([e[\"winner\"] == \"blue\" for e in eps]),\n",
    "        kill_pct=100 * kills / (n_blue * n_episodes),\n",
    "        death_pct=100 * deaths / (n_red * n_episodes),\n",
    "        kd_ratio=kills / max(1, deaths),\n",
    "        mean_len=np.mean([e[\"frames\"] for e in eps]),\n",
    "    )\n",
    "\n",
    "def fmt(r):\n",
    "    return (f\"[{r['setting']}] win {100*r['win']:5.1f}% | draw {100*r['draw']:5.1f}% | \"\n",
    "            f\"loss {100*r['loss']:5.1f}% | kill {r['kill_pct']:5.1f}% | death {r['death_pct']:5.1f}% | \"\n",
    "            f\"K/D {r['kd_ratio']:.2f} | len {r['mean_len']:.0f}\")\n",
    "\n",
    "for s in [\"easy\", \"hard\"]:\n",
    "    print(\"random vs random\", fmt(evaluate(RandomPolicy(seed=1), RandomPolicy(seed=2), s, n_episodes=5)))"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "36bb7b2e",
   "metadata": {},
   "source": [
    "## 5. IPPO with CTDE (red team vs random blue team)\n",
    "\n",
    "**Independent PPO** with **parameter sharing**, organised as *centralised training,\n",
    "decentralised execution*:\n",
    "\n",
    "* **Decentralised execution** — every red agent samples its action from the shared actor\n",
    "  $\\pi_\\theta(a_i \\mid o_i)$ using only its own $13\\times13$ observation.\n",
    "* **Centralised training** — one learner collects the transitions of all 81 agents, computes\n",
    "  GAE per agent and updates the shared actor-critic with the clipped PPO loss.\n",
    "* The critic $V_\\phi(o_i)$ is *local* (this is what makes it IPPO).  Replacing it with a\n",
    "  centralised critic $V_\\phi(s)$ on the global state `env.state()` gives **MAPPO**; value\n",
    "  decomposition (VDN / QMIX) instead learns per-agent $Q_i$ mixed into $Q_{tot}(s)$ — both\n",
    "  are part of Subtask A.\n",
    "\n",
    "**Rewards used for learning.** Each agent is rewarded individually. Two pitfalls of the\n",
    "stock battle rewards against a passive (random) opponent:\n",
    "\n",
    "1. with `step_reward = -0.005` and `dead_penalty = -0.1`, dying early is *cheaper* than\n",
    "   surviving 500 steps (−0.1 vs −2.5) — plain IPPO learns to commit suicide;\n",
    "2. without a step penalty, kills are too sparse to be discovered — agents learn to idle.\n",
    "\n",
    "The kit therefore trains with `step_reward = 0`, `dead_penalty = -1`, `attack_penalty = -0.02`\n",
    "and a **potential-based** shaping term $F = c\\,(\\gamma\\,\\phi(o') - \\phi(o))$ with\n",
    "$\\phi(o)$ = number of enemies visible in the agent's observation (Ng et al., 1999: this does\n",
    "not change the optimal policies).  Evaluation never uses rewards — only the game outcome.\n",
    "Truncated episodes are bootstrapped with $V(o_{T})$."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 7,
   "id": "0ea4f8ea",
   "metadata": {
    "execution": {
     "iopub.execute_input": "2026-11-15T10:26:23.746517Z",
     "iopub.status.busy": "2026-11-15T10:26:23.746357Z",
     "iopub.status.idle": "2026-11-15T10:26:23.751931Z",
     "shell.execute_reply": "2026-11-15T10:26:23.751306Z"
    }
   },
   "outputs": [],
   "source": [
    "class ActorCritic(nn.Module):\n",
    "    def __init__(self, obs_shape=(13, 13, 7), n_actions=bz.N_ACTIONS, hidden=256):\n",
    "        super().__init__()\n",
    "        h, w, c = obs_shape\n",
    "        self.trunk = nn.Sequential(\n",
    "            nn.Conv2d(c, 32, 3), nn.ReLU(),\n",
    "            nn.Conv2d(32, 32, 3), nn.ReLU(),\n",
    "            nn.Flatten(), nn.Linear(32 * (h - 4) * (w - 4), hidden), nn.ReLU())\n",
    "        self.pi = nn.Linear(hidden, n_actions)\n",
    "        self.v = nn.Linear(hidden, 1)\n",
    "        nn.init.orthogonal_(self.pi.weight, 0.01); nn.init.zeros_(self.pi.bias)\n",
    "\n",
    "    def forward(self, obs):                         # obs (B, 13, 13, 7)\n",
    "        z = self.trunk(obs.permute(0, 3, 1, 2))\n",
    "        return self.pi(z), self.v(z).squeeze(-1)\n",
    "\n",
    "class Actor(nn.Module):                             # exported part (decentralised execution)\n",
    "    def __init__(self, ac):\n",
    "        super().__init__(); self.trunk, self.pi = ac.trunk, ac.pi\n",
    "    def forward(self, obs):\n",
    "        return self.pi(self.trunk(obs.permute(0, 3, 1, 2)))\n",
    "\n",
    "def export_actor(ac, path):\n",
    "    actor = Actor(ac).cpu().eval()\n",
    "    torch.jit.save(torch.jit.trace(actor, torch.zeros(1, 13, 13, 7)), path)\n",
    "    ac.to(DEVICE)\n",
    "    return path"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 8,
   "id": "9d841ed1",
   "metadata": {
    "execution": {
     "iopub.execute_input": "2026-11-15T10:26:23.753668Z",
     "iopub.status.busy": "2026-11-15T10:26:23.753519Z",
     "iopub.status.idle": "2026-11-15T10:26:23.770786Z",
     "shell.execute_reply": "2026-11-15T10:26:23.769973Z"
    }
   },
   "outputs": [],
   "source": [
    "CFG = dict(\n",
    "    train_minutes=10,     # wall-clock training budget per setting  (homework max: 60 min in total)\n",
    "    max_cycles=500,       # episode length\n",
    "    rollout_len=128,      # env steps per PPO iteration (x 81 agents)\n",
    "    gamma=0.99, gae_lambda=0.95,\n",
    "    lr=3e-4, epochs=4, minibatch=4096,\n",
    "    clip=0.2, ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5,\n",
    "    # training-only reward shaping (evaluation always uses the true game outcome):\n",
    "    reward_args=dict(step_reward=0.0, dead_penalty=-1.0, attack_penalty=-0.02),\n",
    "    approach_coef=0.05,   # potential-based shaping: + coef * (gamma * phi(o') - phi(o)), phi = #visible enemies\n",
    ")\n",
    "\n",
    "def train_ippo(setting, cfg=CFG, opponent=None, seed=0, log_every=10):\n",
    "    seed_everything(seed)\n",
    "    env = bz.parallel_env(setting, max_cycles=cfg[\"max_cycles\"], seed=seed, **cfg.get(\"reward_args\", {}))\n",
    "    opponent = opponent or RandomPolicy(seed=seed + 1)\n",
    "    R, B = team_names(env, \"red\"), team_names(env, \"blue\")\n",
    "    N, T = len(R), cfg[\"rollout_len\"]\n",
    "    ac = ActorCritic().to(DEVICE)\n",
    "    opt = torch.optim.Adam(ac.parameters(), lr=cfg[\"lr\"], eps=1e-5)\n",
    "\n",
    "    buf_obs = torch.zeros((T, N, 13, 13, 7), device=DEVICE)\n",
    "    buf_act = torch.zeros((T, N), dtype=torch.long, device=DEVICE)\n",
    "    buf_logp, buf_val, buf_rew, buf_done, buf_mask = (torch.zeros((T, N), device=DEVICE) for _ in range(5))\n",
    "\n",
    "    obs, _ = env.reset(seed=seed)\n",
    "    live = set(env.agents)\n",
    "    x, m = stack_obs(obs, R, live)\n",
    "    ep_ret = np.zeros(N); history, episodes = [], []\n",
    "    t_start, it, env_steps = time.time(), 0, 0\n",
    "    budget = cfg[\"train_minutes\"] * 60\n",
    "\n",
    "    while time.time() - t_start < budget:\n",
    "        it += 1\n",
    "        # ---------------- rollout (decentralised execution) ----------------\n",
    "        for t in range(T):\n",
    "            xt = torch.as_tensor(x, device=DEVICE); mt = torch.as_tensor(m, device=DEVICE)\n",
    "            with torch.no_grad():\n",
    "                logits, v = ac(xt)\n",
    "                dist = torch.distributions.Categorical(logits=logits)\n",
    "                a = dist.sample()\n",
    "            buf_obs[t], buf_act[t], buf_logp[t], buf_val[t], buf_mask[t] = xt, a, dist.log_prob(a), v, mt\n",
    "            a_np = a.cpu().numpy()\n",
    "            xb, mb = stack_obs(obs, B, live)\n",
    "            ab = opponent.act(xb)\n",
    "            actions = {n: int(u) for n, u, k in zip(R, a_np, m) if k}\n",
    "            actions.update({n: int(u) for n, u, k in zip(B, ab, mb) if k})\n",
    "            obs, rew, term, trunc, _ = env.step(actions)\n",
    "            env_steps += 1\n",
    "\n",
    "            r = np.array([rew.get(n, 0.0) for n in R], dtype=np.float32)\n",
    "            d = np.array([float(term.get(n, False) or trunc.get(n, False)) for n in R], dtype=np.float32)\n",
    "            ep_ret += r * m\n",
    "            if cfg[\"approach_coef\"]:  # potential-based shaping, phi(o) = #visible enemies\n",
    "                phi = x[..., 3].sum((1, 2))\n",
    "                phi_next = np.array([obs[n][..., 3].sum() if (n in obs and not term.get(n, False)) else 0.0\n",
    "                                     for n in R], dtype=np.float32)\n",
    "                r += cfg[\"approach_coef\"] * (cfg[\"gamma\"] * phi_next - phi)\n",
    "            tr = [i for i, n in enumerate(R) if trunc.get(n, False) and not term.get(n, False)]\n",
    "            if tr:  # bootstrap truncated agents with V(o_T)\n",
    "                with torch.no_grad():\n",
    "                    _, v_last = ac(torch.as_tensor(np.stack([obs[R[i]] for i in tr]), device=DEVICE))\n",
    "                r[tr] += cfg[\"gamma\"] * v_last.cpu().numpy()\n",
    "            buf_rew[t] = torch.as_tensor(r * m, device=DEVICE)\n",
    "            buf_done[t] = torch.as_tensor(d * m, device=DEVICE)\n",
    "\n",
    "            if not env.agents:  # episode over -> log and reset\n",
    "                st = env.get_stats(); st[\"return\"] = float(ep_ret.mean()); episodes.append(st)\n",
    "                ep_ret[:] = 0\n",
    "                obs, _ = env.reset()\n",
    "            live = set(env.agents)\n",
    "            x, m = stack_obs(obs, R, live)\n",
    "\n",
    "        # ---------------- GAE per agent ----------------\n",
    "        with torch.no_grad():\n",
    "            _, next_v = ac(torch.as_tensor(x, device=DEVICE))\n",
    "            next_v = next_v * torch.as_tensor(m, device=DEVICE)\n",
    "            adv = torch.zeros((T, N), device=DEVICE); last = torch.zeros(N, device=DEVICE)\n",
    "            for t in reversed(range(T)):\n",
    "                nv = next_v if t == T - 1 else buf_val[t + 1]\n",
    "                nonterm = 1.0 - buf_done[t]\n",
    "                delta = buf_rew[t] + cfg[\"gamma\"] * nv * nonterm - buf_val[t]\n",
    "                last = (delta + cfg[\"gamma\"] * cfg[\"gae_lambda\"] * nonterm * last) * buf_mask[t]\n",
    "                adv[t] = last\n",
    "            ret = adv + buf_val\n",
    "\n",
    "        # ---------------- PPO update (centralised training) ----------------\n",
    "        valid = buf_mask.flatten() > 0\n",
    "        b_obs = buf_obs.flatten(0, 1)[valid]; b_act = buf_act.flatten()[valid]\n",
    "        b_logp = buf_logp.flatten()[valid]; b_adv = adv.flatten()[valid]; b_ret = ret.flatten()[valid]\n",
    "        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)\n",
    "        n = len(b_act)\n",
    "        for _ in range(cfg[\"epochs\"]):\n",
    "            perm = torch.randperm(n, device=DEVICE)\n",
    "            for s in range(0, n, cfg[\"minibatch\"]):\n",
    "                idx = perm[s:s + cfg[\"minibatch\"]]\n",
    "                logits, v = ac(b_obs[idx])\n",
    "                dist = torch.distributions.Categorical(logits=logits)\n",
    "                ratio = (dist.log_prob(b_act[idx]) - b_logp[idx]).exp()\n",
    "                pg = -torch.min(ratio * b_adv[idx],\n",
    "                                ratio.clamp(1 - cfg[\"clip\"], 1 + cfg[\"clip\"]) * b_adv[idx]).mean()\n",
    "                vf = F.mse_loss(v, b_ret[idx])\n",
    "                ent = dist.entropy().mean()\n",
    "                loss = pg + cfg[\"vf_coef\"] * vf - cfg[\"ent_coef\"] * ent\n",
    "                opt.zero_grad(); loss.backward()\n",
    "                nn.utils.clip_grad_norm_(ac.parameters(), cfg[\"max_grad_norm\"]); opt.step()\n",
    "\n",
    "        recent = episodes[-10:]\n",
    "        history.append(dict(\n",
    "            iter=it, minutes=(time.time() - t_start) / 60, env_steps=env_steps, episodes=len(episodes),\n",
    "            win=np.mean([e[\"winner\"] == \"red\" for e in recent]) if recent else np.nan,\n",
    "            kill_pct=np.mean([100 * e[\"red_kills\"] / e[\"n_blue\"] for e in recent]) if recent else np.nan,\n",
    "            death_pct=np.mean([100 * e[\"red_deaths\"] / e[\"n_red\"] for e in recent]) if recent else np.nan,\n",
    "            ret=np.mean([e[\"return\"] for e in recent]) if recent else np.nan,\n",
    "            entropy=ent.item(), value_loss=vf.item()))\n",
    "        if it % log_every == 0:\n",
    "            h = history[-1]\n",
    "            print(f\"[{setting}] it {it:4d} | {h['minutes']:5.1f} min | steps {env_steps:7d} | eps {len(episodes):4d} | \"\n",
    "                  f\"win {h['win']:.2f} | kill {h['kill_pct']:5.1f}% | death {h['death_pct']:5.1f}% | \"\n",
    "                  f\"ret {h['ret']:6.2f} | ent {h['entropy']:.2f}\")\n",
    "    return ac, history, episodes"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "64d9e330",
   "metadata": {},
   "source": [
    "## 6. Training — easy setting (10 minutes)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 9,
   "id": "f3484c29",
   "metadata": {
    "execution": {
     "iopub.execute_input": "2026-11-15T10:26:23.772371Z",
     "iopub.status.busy": "2026-11-15T10:26:23.772217Z",
     "iopub.status.idle": "2026-11-15T10:36:25.308285Z",
     "shell.execute_reply": "2026-11-15T10:36:25.307588Z"
    }
   },
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it   10 |   0.1 min | steps    1280 | eps    2 | win 1.00 | kill   4.3% | death   1.2% | ret  -1.88 | ent 2.89\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it   20 |   0.2 min | steps    2560 | eps    5 | win 0.40 | kill   2.2% | death  11.1% | ret  -1.12 | ent 2.64\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it   30 |   0.3 min | steps    3840 | eps    7 | win 0.29 | kill   1.9% | death  14.3% | ret  -0.84 | ent 2.62\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it   40 |   0.4 min | steps    5120 | eps   10 | win 0.20 | kill   3.0% | death  14.9% | ret  -0.52 | ent 2.53\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it   50 |   0.5 min | steps    6400 | eps   12 | win 0.10 | kill   6.2% | death  18.8% | ret   0.10 | ent 2.57\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it   60 |   0.5 min | steps    7680 | eps   15 | win 0.40 | kill  18.3% | death  16.4% | ret   0.99 | ent 2.49\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it   70 |   0.6 min | steps    8960 | eps   17 | win 0.60 | kill  28.6% | death  14.2% | ret   1.64 | ent 2.50\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it   80 |   0.7 min | steps   10240 | eps   20 | win 0.90 | kill  41.7% | death  11.2% | ret   2.48 | ent 2.40\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it   90 |   0.8 min | steps   11520 | eps   23 | win 1.00 | kill  56.3% | death   8.6% | ret   3.38 | ent 2.47\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  100 |   0.9 min | steps   12800 | eps   25 | win 1.00 | kill  66.5% | death   8.3% | ret   3.98 | ent 2.41\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  110 |   1.0 min | steps   14080 | eps   29 | win 1.00 | kill  87.0% | death   7.8% | ret   5.11 | ent 2.48\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  120 |   1.0 min | steps   15360 | eps   33 | win 1.00 | kill  99.0% | death   6.4% | ret   5.68 | ent 2.46\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  130 |   1.1 min | steps   16640 | eps   37 | win 1.00 | kill  99.4% | death   5.7% | ret   5.69 | ent 2.16\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  140 |   1.2 min | steps   17920 | eps   43 | win 1.00 | kill  99.6% | death   3.5% | ret   5.74 | ent 2.15\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  150 |   1.3 min | steps   19200 | eps   51 | win 1.00 | kill  99.9% | death   4.7% | ret   5.77 | ent 1.92\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  160 |   1.4 min | steps   20480 | eps   62 | win 1.00 | kill 100.0% | death   3.2% | ret   5.78 | ent 1.81\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  170 |   1.4 min | steps   21760 | eps   73 | win 1.00 | kill 100.0% | death   3.5% | ret   5.78 | ent 1.65\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  180 |   1.5 min | steps   23040 | eps   86 | win 1.00 | kill 100.0% | death   2.0% | ret   5.79 | ent 2.02\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  190 |   1.6 min | steps   24320 | eps   95 | win 1.00 | kill 100.0% | death   1.1% | ret   5.81 | ent 1.59\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  200 |   1.7 min | steps   25600 | eps  107 | win 1.00 | kill 100.0% | death   1.2% | ret   5.80 | ent 1.65\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  210 |   1.8 min | steps   26880 | eps  117 | win 1.00 | kill 100.0% | death   1.5% | ret   5.80 | ent 1.42\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  220 |   1.9 min | steps   28160 | eps  132 | win 1.00 | kill 100.0% | death   1.7% | ret   5.80 | ent 1.59\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  230 |   1.9 min | steps   29440 | eps  142 | win 1.00 | kill  99.9% | death   0.9% | ret   5.81 | ent 1.85\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  240 |   2.0 min | steps   30720 | eps  156 | win 1.00 | kill 100.0% | death   1.5% | ret   5.82 | ent 2.04\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  250 |   2.1 min | steps   32000 | eps  165 | win 1.00 | kill 100.0% | death   1.2% | ret   5.80 | ent 1.45\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  260 |   2.2 min | steps   33280 | eps  176 | win 1.00 | kill  99.9% | death   1.9% | ret   5.81 | ent 1.50\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  270 |   2.3 min | steps   34560 | eps  186 | win 1.00 | kill 100.0% | death   1.0% | ret   5.82 | ent 2.11\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  280 |   2.4 min | steps   35840 | eps  197 | win 1.00 | kill 100.0% | death   1.2% | ret   5.83 | ent 1.55\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  290 |   2.4 min | steps   37120 | eps  213 | win 1.00 | kill 100.0% | death   0.5% | ret   5.84 | ent 1.41\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  300 |   2.5 min | steps   38400 | eps  225 | win 1.00 | kill 100.0% | death   0.9% | ret   5.82 | ent 1.67\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  310 |   2.6 min | steps   39680 | eps  238 | win 1.00 | kill 100.0% | death   1.2% | ret   5.81 | ent 1.92\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  320 |   2.7 min | steps   40960 | eps  252 | win 1.00 | kill 100.0% | death   1.1% | ret   5.81 | ent 1.66\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  330 |   2.8 min | steps   42240 | eps  265 | win 1.00 | kill 100.0% | death   0.7% | ret   5.80 | ent 1.71\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  340 |   2.9 min | steps   43520 | eps  279 | win 1.00 | kill 100.0% | death   1.4% | ret   5.82 | ent 1.58\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  350 |   2.9 min | steps   44800 | eps  293 | win 1.00 | kill 100.0% | death   1.1% | ret   5.83 | ent 1.48\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  360 |   3.0 min | steps   46080 | eps  312 | win 1.00 | kill 100.0% | death   0.7% | ret   5.84 | ent 1.46\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  370 |   3.1 min | steps   47360 | eps  324 | win 1.00 | kill 100.0% | death   0.5% | ret   5.86 | ent 1.65\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  380 |   3.2 min | steps   48640 | eps  338 | win 1.00 | kill 100.0% | death   0.7% | ret   5.84 | ent 2.11\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  390 |   3.3 min | steps   49920 | eps  353 | win 1.00 | kill 100.0% | death   0.9% | ret   5.85 | ent 1.40\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  400 |   3.3 min | steps   51200 | eps  366 | win 1.00 | kill 100.0% | death   0.7% | ret   5.83 | ent 1.51\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  410 |   3.4 min | steps   52480 | eps  380 | win 1.00 | kill 100.0% | death   0.4% | ret   5.81 | ent 2.39\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  420 |   3.5 min | steps   53760 | eps  397 | win 1.00 | kill 100.0% | death   0.5% | ret   5.83 | ent 1.50\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  430 |   3.6 min | steps   55040 | eps  406 | win 1.00 | kill  99.9% | death   0.4% | ret   5.79 | ent 2.19\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  440 |   3.7 min | steps   56320 | eps  421 | win 1.00 | kill 100.0% | death   0.9% | ret   5.84 | ent 2.18\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  450 |   3.8 min | steps   57600 | eps  433 | win 1.00 | kill 100.0% | death   0.2% | ret   5.86 | ent 2.19\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  460 |   3.8 min | steps   58880 | eps  451 | win 1.00 | kill 100.0% | death   0.7% | ret   5.85 | ent 1.14\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  470 |   3.9 min | steps   60160 | eps  467 | win 1.00 | kill 100.0% | death   0.4% | ret   5.83 | ent 1.36\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  480 |   4.0 min | steps   61440 | eps  476 | win 1.00 | kill 100.0% | death   0.2% | ret   5.82 | ent 1.81\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  490 |   4.1 min | steps   62720 | eps  489 | win 1.00 | kill 100.0% | death   0.7% | ret   5.84 | ent 1.78\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  500 |   4.2 min | steps   64000 | eps  504 | win 1.00 | kill 100.0% | death   0.4% | ret   5.85 | ent 1.28\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  510 |   4.3 min | steps   65280 | eps  520 | win 1.00 | kill 100.0% | death   1.1% | ret   5.83 | ent 1.40\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  520 |   4.3 min | steps   66560 | eps  535 | win 1.00 | kill 100.0% | death   0.5% | ret   5.85 | ent 2.02\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  530 |   4.4 min | steps   67840 | eps  551 | win 1.00 | kill 100.0% | death   0.2% | ret   5.85 | ent 2.06\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  540 |   4.5 min | steps   69120 | eps  563 | win 1.00 | kill 100.0% | death   0.6% | ret   5.85 | ent 1.39\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  550 |   4.6 min | steps   70400 | eps  579 | win 1.00 | kill 100.0% | death   0.4% | ret   5.86 | ent 1.65\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  560 |   4.7 min | steps   71680 | eps  600 | win 1.00 | kill 100.0% | death   1.0% | ret   5.85 | ent 1.37\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  570 |   4.8 min | steps   72960 | eps  621 | win 1.00 | kill 100.0% | death   0.5% | ret   5.86 | ent 1.15\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  580 |   4.8 min | steps   74240 | eps  636 | win 1.00 | kill 100.0% | death   0.7% | ret   5.85 | ent 1.57\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  590 |   4.9 min | steps   75520 | eps  649 | win 1.00 | kill 100.0% | death   0.9% | ret   5.83 | ent 1.23\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  600 |   5.0 min | steps   76800 | eps  673 | win 1.00 | kill 100.0% | death   0.1% | ret   5.86 | ent 1.16\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  610 |   5.1 min | steps   78080 | eps  697 | win 1.00 | kill 100.0% | death   0.7% | ret   5.86 | ent 1.85\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  620 |   5.2 min | steps   79360 | eps  719 | win 1.00 | kill 100.0% | death   0.5% | ret   5.85 | ent 1.66\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  630 |   5.3 min | steps   80640 | eps  734 | win 1.00 | kill 100.0% | death   0.1% | ret   5.86 | ent 2.10\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  640 |   5.3 min | steps   81920 | eps  750 | win 1.00 | kill 100.0% | death   1.0% | ret   5.84 | ent 2.15\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  650 |   5.4 min | steps   83200 | eps  762 | win 1.00 | kill 100.0% | death   0.9% | ret   5.85 | ent 2.09\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  660 |   5.5 min | steps   84480 | eps  776 | win 1.00 | kill 100.0% | death   0.4% | ret   5.86 | ent 2.17\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  670 |   5.6 min | steps   85760 | eps  794 | win 1.00 | kill 100.0% | death   0.5% | ret   5.86 | ent 0.98\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  680 |   5.7 min | steps   87040 | eps  809 | win 1.00 | kill 100.0% | death   0.5% | ret   5.86 | ent 2.03\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  690 |   5.8 min | steps   88320 | eps  824 | win 1.00 | kill 100.0% | death   0.9% | ret   5.85 | ent 1.07\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  700 |   5.8 min | steps   89600 | eps  838 | win 1.00 | kill  99.9% | death   0.1% | ret   5.82 | ent 1.06\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  710 |   5.9 min | steps   90880 | eps  856 | win 1.00 | kill 100.0% | death   0.7% | ret   5.86 | ent 1.10\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  720 |   6.0 min | steps   92160 | eps  881 | win 1.00 | kill 100.0% | death   0.6% | ret   5.86 | ent 1.56\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  730 |   6.1 min | steps   93440 | eps  908 | win 1.00 | kill 100.0% | death   0.2% | ret   5.86 | ent 1.21\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  740 |   6.2 min | steps   94720 | eps  934 | win 1.00 | kill 100.0% | death   0.6% | ret   5.86 | ent 1.02\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  750 |   6.3 min | steps   96000 | eps  962 | win 1.00 | kill 100.0% | death   0.4% | ret   5.87 | ent 0.90\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  760 |   6.4 min | steps   97280 | eps  979 | win 1.00 | kill  99.9% | death   0.2% | ret   5.84 | ent 1.09\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  770 |   6.4 min | steps   98560 | eps 1005 | win 1.00 | kill 100.0% | death   0.4% | ret   5.86 | ent 1.27\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  780 |   6.5 min | steps   99840 | eps 1017 | win 1.00 | kill 100.0% | death   0.4% | ret   5.86 | ent 2.13\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  790 |   6.6 min | steps  101120 | eps 1030 | win 1.00 | kill 100.0% | death   0.5% | ret   5.86 | ent 1.17\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  800 |   6.7 min | steps  102400 | eps 1056 | win 1.00 | kill 100.0% | death   0.7% | ret   5.86 | ent 1.01\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  810 |   6.8 min | steps  103680 | eps 1084 | win 1.00 | kill 100.0% | death   0.7% | ret   5.86 | ent 0.88\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  820 |   6.9 min | steps  104960 | eps 1105 | win 1.00 | kill 100.0% | death   0.5% | ret   5.86 | ent 1.99\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  830 |   6.9 min | steps  106240 | eps 1130 | win 1.00 | kill 100.0% | death   0.5% | ret   5.86 | ent 0.90\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  840 |   7.0 min | steps  107520 | eps 1151 | win 1.00 | kill 100.0% | death   0.4% | ret   5.87 | ent 0.92\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  850 |   7.1 min | steps  108800 | eps 1179 | win 1.00 | kill 100.0% | death   0.1% | ret   5.87 | ent 0.83\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  860 |   7.2 min | steps  110080 | eps 1204 | win 1.00 | kill 100.0% | death   0.2% | ret   5.86 | ent 1.04\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  870 |   7.3 min | steps  111360 | eps 1223 | win 1.00 | kill 100.0% | death   0.4% | ret   5.87 | ent 0.92\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  880 |   7.4 min | steps  112640 | eps 1249 | win 1.00 | kill 100.0% | death   0.2% | ret   5.87 | ent 1.62\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  890 |   7.4 min | steps  113920 | eps 1270 | win 1.00 | kill 100.0% | death   0.4% | ret   5.86 | ent 0.75\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  900 |   7.5 min | steps  115200 | eps 1300 | win 1.00 | kill 100.0% | death   0.2% | ret   5.86 | ent 0.75\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  910 |   7.6 min | steps  116480 | eps 1320 | win 1.00 | kill 100.0% | death   0.4% | ret   5.85 | ent 1.26\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  920 |   7.7 min | steps  117760 | eps 1348 | win 1.00 | kill 100.0% | death   0.4% | ret   5.86 | ent 1.70\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  930 |   7.8 min | steps  119040 | eps 1379 | win 1.00 | kill 100.0% | death   0.6% | ret   5.86 | ent 0.92\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  940 |   7.9 min | steps  120320 | eps 1398 | win 1.00 | kill 100.0% | death   0.1% | ret   5.87 | ent 1.16\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  950 |   7.9 min | steps  121600 | eps 1420 | win 1.00 | kill 100.0% | death   0.5% | ret   5.86 | ent 0.88\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  960 |   8.0 min | steps  122880 | eps 1438 | win 1.00 | kill 100.0% | death   0.2% | ret   5.86 | ent 0.99\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  970 |   8.1 min | steps  124160 | eps 1465 | win 1.00 | kill 100.0% | death   0.4% | ret   5.86 | ent 0.75\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  980 |   8.2 min | steps  125440 | eps 1495 | win 1.00 | kill 100.0% | death   0.6% | ret   5.86 | ent 0.93\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it  990 |   8.3 min | steps  126720 | eps 1507 | win 1.00 | kill 100.0% | death   0.1% | ret   5.86 | ent 0.84\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it 1000 |   8.4 min | steps  128000 | eps 1525 | win 1.00 | kill 100.0% | death   0.5% | ret   5.86 | ent 1.97\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it 1010 |   8.4 min | steps  129280 | eps 1536 | win 1.00 | kill  99.9% | death   0.2% | ret   5.86 | ent 0.83\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it 1020 |   8.5 min | steps  130560 | eps 1559 | win 1.00 | kill 100.0% | death   0.0% | ret   5.87 | ent 1.10\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it 1030 |   8.6 min | steps  131840 | eps 1576 | win 1.00 | kill 100.0% | death   0.6% | ret   5.86 | ent 0.82\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it 1040 |   8.7 min | steps  133120 | eps 1596 | win 1.00 | kill 100.0% | death   0.1% | ret   5.87 | ent 0.71\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it 1050 |   8.8 min | steps  134400 | eps 1623 | win 1.00 | kill 100.0% | death   0.2% | ret   5.87 | ent 0.66\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it 1060 |   8.9 min | steps  135680 | eps 1650 | win 1.00 | kill 100.0% | death   0.4% | ret   5.86 | ent 0.66\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it 1070 |   9.0 min | steps  136960 | eps 1673 | win 1.00 | kill 100.0% | death   0.4% | ret   5.86 | ent 1.02\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it 1080 |   9.0 min | steps  138240 | eps 1703 | win 1.00 | kill 100.0% | death   0.5% | ret   5.86 | ent 0.88\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it 1090 |   9.1 min | steps  139520 | eps 1732 | win 1.00 | kill 100.0% | death   0.0% | ret   5.87 | ent 0.72\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it 1100 |   9.2 min | steps  140800 | eps 1760 | win 1.00 | kill 100.0% | death   0.4% | ret   5.86 | ent 1.03\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it 1110 |   9.3 min | steps  142080 | eps 1780 | win 1.00 | kill  99.9% | death   0.4% | ret   5.85 | ent 0.75\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it 1120 |   9.4 min | steps  143360 | eps 1799 | win 1.00 | kill 100.0% | death   0.7% | ret   5.85 | ent 1.87\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it 1130 |   9.5 min | steps  144640 | eps 1813 | win 1.00 | kill 100.0% | death   0.1% | ret   5.86 | ent 0.79\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it 1140 |   9.5 min | steps  145920 | eps 1834 | win 1.00 | kill 100.0% | death   0.2% | ret   5.86 | ent 0.96\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it 1150 |   9.6 min | steps  147200 | eps 1862 | win 1.00 | kill 100.0% | death   0.6% | ret   5.86 | ent 0.76\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it 1160 |   9.7 min | steps  148480 | eps 1883 | win 1.00 | kill 100.0% | death   0.1% | ret   5.87 | ent 0.74\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it 1170 |   9.8 min | steps  149760 | eps 1911 | win 1.00 | kill 100.0% | death   0.0% | ret   5.87 | ent 1.23\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it 1180 |   9.9 min | steps  151040 | eps 1937 | win 1.00 | kill 100.0% | death   0.7% | ret   5.86 | ent 0.98\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[easy] it 1190 |  10.0 min | steps  152320 | eps 1963 | win 1.00 | kill 100.0% | death   0.9% | ret   5.86 | ent 1.03\n"
     ]
    },
    {
     "data": {
      "text/plain": [
       "'./outputs/ippo_easy.pt'"
      ]
     },
     "execution_count": 9,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "ac_easy, hist_easy, eps_easy = train_ippo(\"easy\")\n",
    "torch.save(ac_easy.state_dict(), f\"{OUT_DIR}/ippo_easy_ac.pt\")\n",
    "export_actor(ac_easy, f\"{OUT_DIR}/ippo_easy.pt\")"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "183e34b5",
   "metadata": {},
   "source": [
    "## 7. Training — hard setting (10 minutes)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 10,
   "id": "007779d6",
   "metadata": {
    "execution": {
     "iopub.execute_input": "2026-11-15T10:36:25.310065Z",
     "iopub.status.busy": "2026-11-15T10:36:25.309851Z",
     "iopub.status.idle": "2026-11-15T10:46:25.485195Z",
     "shell.execute_reply": "2026-11-15T10:46:25.484292Z"
    }
   },
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it   10 |   0.1 min | steps    1280 | eps    2 | win 0.50 | kill   5.6% | death   3.1% | ret  -1.67 | ent 2.90\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it   20 |   0.2 min | steps    2560 | eps    5 | win 0.20 | kill   4.9% | death   6.4% | ret  -1.05 | ent 2.73\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it   30 |   0.3 min | steps    3840 | eps    7 | win 0.14 | kill   3.7% | death  10.9% | ret  -0.88 | ent 2.43\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it   40 |   0.4 min | steps    5120 | eps   10 | win 0.10 | kill   2.6% | death  11.6% | ret  -0.62 | ent 2.48\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it   50 |   0.4 min | steps    6400 | eps   12 | win 0.00 | kill   1.9% | death  15.3% | ret  -0.24 | ent 2.49\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it   60 |   0.5 min | steps    7680 | eps   15 | win 0.10 | kill   3.8% | death  22.2% | ret   0.24 | ent 2.42\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it   70 |   0.6 min | steps    8960 | eps   17 | win 0.20 | kill   9.6% | death  21.9% | ret   0.73 | ent 2.40\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it   80 |   0.7 min | steps   10240 | eps   20 | win 0.50 | kill  23.0% | death  21.6% | ret   1.64 | ent 2.42\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it   90 |   0.8 min | steps   11520 | eps   23 | win 0.80 | kill  44.3% | death  15.3% | ret   2.98 | ent 2.35\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  100 |   0.9 min | steps   12800 | eps   25 | win 0.90 | kill  60.2% | death  12.1% | ret   3.81 | ent 2.47\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  110 |   0.9 min | steps   14080 | eps   29 | win 1.00 | kill  86.9% | death   6.3% | ret   5.15 | ent 2.07\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  120 |   1.0 min | steps   15360 | eps   33 | win 1.00 | kill  98.6% | death   4.2% | ret   5.60 | ent 2.48\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  130 |   1.1 min | steps   16640 | eps   42 | win 1.00 | kill  99.9% | death   4.6% | ret   5.56 | ent 2.14\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  140 |   1.2 min | steps   17920 | eps   49 | win 1.00 | kill 100.0% | death   3.2% | ret   5.59 | ent 1.85\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  150 |   1.3 min | steps   19200 | eps   55 | win 1.00 | kill  99.9% | death   2.3% | ret   5.62 | ent 1.73\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  160 |   1.4 min | steps   20480 | eps   67 | win 1.00 | kill 100.0% | death   1.9% | ret   5.70 | ent 1.59\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  170 |   1.4 min | steps   21760 | eps   74 | win 1.00 | kill  99.9% | death   2.1% | ret   5.67 | ent 1.98\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  180 |   1.5 min | steps   23040 | eps   82 | win 1.00 | kill 100.0% | death   2.0% | ret   5.68 | ent 1.83\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  190 |   1.6 min | steps   24320 | eps   92 | win 1.00 | kill 100.0% | death   1.4% | ret   5.73 | ent 1.68\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  200 |   1.7 min | steps   25600 | eps  100 | win 1.00 | kill  99.9% | death   1.4% | ret   5.70 | ent 1.83\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  210 |   1.8 min | steps   26880 | eps  107 | win 1.00 | kill  99.8% | death   1.4% | ret   5.71 | ent 1.52\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  220 |   1.8 min | steps   28160 | eps  116 | win 1.00 | kill 100.0% | death   1.0% | ret   5.73 | ent 1.89\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  230 |   1.9 min | steps   29440 | eps  128 | win 1.00 | kill 100.0% | death   1.2% | ret   5.70 | ent 1.67\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  240 |   2.0 min | steps   30720 | eps  137 | win 1.00 | kill 100.0% | death   0.6% | ret   5.72 | ent 1.80\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  250 |   2.1 min | steps   32000 | eps  150 | win 1.00 | kill 100.0% | death   0.4% | ret   5.74 | ent 1.46\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  260 |   2.2 min | steps   33280 | eps  165 | win 1.00 | kill 100.0% | death   0.7% | ret   5.75 | ent 1.98\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  270 |   2.3 min | steps   34560 | eps  175 | win 1.00 | kill  99.9% | death   0.2% | ret   5.76 | ent 1.59\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  280 |   2.3 min | steps   35840 | eps  187 | win 1.00 | kill 100.0% | death   0.2% | ret   5.77 | ent 1.90\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  290 |   2.4 min | steps   37120 | eps  198 | win 1.00 | kill  99.9% | death   0.2% | ret   5.75 | ent 1.80\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  300 |   2.5 min | steps   38400 | eps  207 | win 1.00 | kill 100.0% | death   0.1% | ret   5.77 | ent 1.78\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  310 |   2.6 min | steps   39680 | eps  213 | win 1.00 | kill  99.8% | death   0.4% | ret   5.76 | ent 1.41\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  320 |   2.7 min | steps   40960 | eps  222 | win 1.00 | kill 100.0% | death   0.9% | ret   5.78 | ent 2.07\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  330 |   2.7 min | steps   42240 | eps  228 | win 1.00 | kill  99.8% | death   2.0% | ret   5.76 | ent 1.77\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  340 |   2.8 min | steps   43520 | eps  244 | win 1.00 | kill 100.0% | death   0.7% | ret   5.82 | ent 1.29\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  350 |   2.9 min | steps   44800 | eps  255 | win 1.00 | kill 100.0% | death   0.5% | ret   5.81 | ent 1.35\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  360 |   3.0 min | steps   46080 | eps  270 | win 1.00 | kill 100.0% | death   0.1% | ret   5.81 | ent 1.43\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  370 |   3.1 min | steps   47360 | eps  284 | win 1.00 | kill 100.0% | death   0.4% | ret   5.82 | ent 1.27\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  380 |   3.2 min | steps   48640 | eps  305 | win 1.00 | kill 100.0% | death   0.4% | ret   5.82 | ent 1.71\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  390 |   3.2 min | steps   49920 | eps  314 | win 1.00 | kill  99.9% | death   0.2% | ret   5.81 | ent 1.37\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  400 |   3.3 min | steps   51200 | eps  331 | win 1.00 | kill 100.0% | death   0.4% | ret   5.83 | ent 1.18\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  410 |   3.4 min | steps   52480 | eps  349 | win 1.00 | kill 100.0% | death   0.5% | ret   5.84 | ent 2.03\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  420 |   3.5 min | steps   53760 | eps  370 | win 1.00 | kill 100.0% | death   0.2% | ret   5.83 | ent 1.40\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  430 |   3.6 min | steps   55040 | eps  392 | win 1.00 | kill 100.0% | death   0.0% | ret   5.83 | ent 1.45\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  440 |   3.7 min | steps   56320 | eps  414 | win 1.00 | kill 100.0% | death   0.0% | ret   5.84 | ent 2.06\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  450 |   3.7 min | steps   57600 | eps  429 | win 1.00 | kill 100.0% | death   0.1% | ret   5.79 | ent 1.80\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  460 |   3.8 min | steps   58880 | eps  448 | win 1.00 | kill 100.0% | death   0.0% | ret   5.83 | ent 1.19\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  470 |   3.9 min | steps   60160 | eps  463 | win 1.00 | kill  99.9% | death   0.0% | ret   5.81 | ent 1.77\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  480 |   4.0 min | steps   61440 | eps  481 | win 1.00 | kill 100.0% | death   0.0% | ret   5.84 | ent 1.04\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  490 |   4.1 min | steps   62720 | eps  500 | win 1.00 | kill 100.0% | death   0.1% | ret   5.84 | ent 1.49\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  500 |   4.2 min | steps   64000 | eps  518 | win 1.00 | kill 100.0% | death   0.4% | ret   5.84 | ent 2.18\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  510 |   4.2 min | steps   65280 | eps  528 | win 1.00 | kill  99.9% | death   0.5% | ret   5.82 | ent 1.41\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  520 |   4.3 min | steps   66560 | eps  545 | win 1.00 | kill 100.0% | death   0.0% | ret   5.85 | ent 1.59\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  530 |   4.4 min | steps   67840 | eps  555 | win 1.00 | kill  99.9% | death   0.2% | ret   5.84 | ent 1.78\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  540 |   4.5 min | steps   69120 | eps  571 | win 1.00 | kill 100.0% | death   0.0% | ret   5.84 | ent 1.71\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  550 |   4.6 min | steps   70400 | eps  595 | win 1.00 | kill 100.0% | death   0.0% | ret   5.85 | ent 1.03\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  560 |   4.7 min | steps   71680 | eps  622 | win 1.00 | kill 100.0% | death   0.1% | ret   5.85 | ent 0.85\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  570 |   4.8 min | steps   72960 | eps  646 | win 1.00 | kill 100.0% | death   0.0% | ret   5.85 | ent 1.04\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  580 |   4.8 min | steps   74240 | eps  653 | win 1.00 | kill  99.9% | death   0.0% | ret   5.82 | ent 1.59\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  590 |   4.9 min | steps   75520 | eps  666 | win 1.00 | kill 100.0% | death   0.2% | ret   5.85 | ent 1.30\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  600 |   5.0 min | steps   76800 | eps  681 | win 1.00 | kill 100.0% | death   0.2% | ret   5.85 | ent 1.08\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  610 |   5.1 min | steps   78080 | eps  705 | win 1.00 | kill 100.0% | death   0.0% | ret   5.86 | ent 1.13\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  620 |   5.2 min | steps   79360 | eps  727 | win 1.00 | kill 100.0% | death   0.2% | ret   5.85 | ent 1.55\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  630 |   5.2 min | steps   80640 | eps  751 | win 1.00 | kill 100.0% | death   0.0% | ret   5.85 | ent 1.61\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  640 |   5.3 min | steps   81920 | eps  767 | win 1.00 | kill 100.0% | death   0.0% | ret   5.86 | ent 1.60\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  650 |   5.4 min | steps   83200 | eps  785 | win 1.00 | kill 100.0% | death   0.2% | ret   5.85 | ent 0.87\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  660 |   5.5 min | steps   84480 | eps  809 | win 1.00 | kill 100.0% | death   0.0% | ret   5.85 | ent 1.09\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  670 |   5.6 min | steps   85760 | eps  820 | win 1.00 | kill  99.9% | death   0.4% | ret   5.83 | ent 1.93\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  680 |   5.7 min | steps   87040 | eps  831 | win 1.00 | kill 100.0% | death   0.5% | ret   5.84 | ent 1.64\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  690 |   5.7 min | steps   88320 | eps  846 | win 1.00 | kill 100.0% | death   0.4% | ret   5.84 | ent 1.16\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  700 |   5.8 min | steps   89600 | eps  862 | win 1.00 | kill 100.0% | death   0.4% | ret   5.85 | ent 1.50\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  710 |   5.9 min | steps   90880 | eps  877 | win 1.00 | kill 100.0% | death   0.5% | ret   5.84 | ent 1.07\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  720 |   6.0 min | steps   92160 | eps  894 | win 1.00 | kill 100.0% | death   0.5% | ret   5.85 | ent 0.97\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  730 |   6.1 min | steps   93440 | eps  912 | win 1.00 | kill  99.9% | death   0.5% | ret   5.83 | ent 0.86\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  740 |   6.2 min | steps   94720 | eps  924 | win 1.00 | kill 100.0% | death   0.2% | ret   5.84 | ent 0.94\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  750 |   6.2 min | steps   96000 | eps  933 | win 1.00 | kill  99.8% | death   0.5% | ret   5.82 | ent 1.18\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  760 |   6.3 min | steps   97280 | eps  949 | win 1.00 | kill 100.0% | death   0.1% | ret   5.84 | ent 1.07\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  770 |   6.4 min | steps   98560 | eps  974 | win 1.00 | kill 100.0% | death   0.4% | ret   5.85 | ent 0.92\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  780 |   6.5 min | steps   99840 | eps  999 | win 1.00 | kill 100.0% | death   0.1% | ret   5.85 | ent 1.13\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  790 |   6.6 min | steps  101120 | eps 1021 | win 1.00 | kill 100.0% | death   0.2% | ret   5.85 | ent 1.52\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  800 |   6.7 min | steps  102400 | eps 1040 | win 1.00 | kill  99.9% | death   0.0% | ret   5.84 | ent 0.74\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  810 |   6.7 min | steps  103680 | eps 1060 | win 1.00 | kill 100.0% | death   0.4% | ret   5.85 | ent 0.84\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  820 |   6.8 min | steps  104960 | eps 1086 | win 1.00 | kill 100.0% | death   0.9% | ret   5.84 | ent 1.14\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  830 |   6.9 min | steps  106240 | eps 1113 | win 1.00 | kill 100.0% | death   0.2% | ret   5.85 | ent 0.98\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  840 |   7.0 min | steps  107520 | eps 1133 | win 1.00 | kill 100.0% | death   0.1% | ret   5.85 | ent 1.04\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  850 |   7.1 min | steps  108800 | eps 1163 | win 1.00 | kill 100.0% | death   0.1% | ret   5.85 | ent 0.83\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  860 |   7.2 min | steps  110080 | eps 1172 | win 1.00 | kill 100.0% | death   0.1% | ret   5.85 | ent 0.95\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  870 |   7.2 min | steps  111360 | eps 1196 | win 1.00 | kill 100.0% | death   0.1% | ret   5.85 | ent 0.72\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  880 |   7.3 min | steps  112640 | eps 1224 | win 1.00 | kill 100.0% | death   0.1% | ret   5.85 | ent 1.04\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  890 |   7.4 min | steps  113920 | eps 1253 | win 1.00 | kill 100.0% | death   0.2% | ret   5.85 | ent 0.84\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  900 |   7.5 min | steps  115200 | eps 1281 | win 1.00 | kill 100.0% | death   0.4% | ret   5.85 | ent 1.05\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  910 |   7.6 min | steps  116480 | eps 1293 | win 1.00 | kill  99.9% | death   0.1% | ret   5.84 | ent 0.82\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  920 |   7.7 min | steps  117760 | eps 1313 | win 1.00 | kill 100.0% | death   0.1% | ret   5.84 | ent 0.85\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  930 |   7.8 min | steps  119040 | eps 1334 | win 1.00 | kill 100.0% | death   0.2% | ret   5.83 | ent 1.09\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  940 |   7.8 min | steps  120320 | eps 1360 | win 1.00 | kill 100.0% | death   0.5% | ret   5.84 | ent 0.96\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  950 |   7.9 min | steps  121600 | eps 1379 | win 1.00 | kill 100.0% | death   0.2% | ret   5.85 | ent 0.89\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  960 |   8.0 min | steps  122880 | eps 1393 | win 1.00 | kill 100.0% | death   0.2% | ret   5.86 | ent 0.85\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  970 |   8.1 min | steps  124160 | eps 1425 | win 1.00 | kill 100.0% | death   0.7% | ret   5.85 | ent 0.69\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  980 |   8.2 min | steps  125440 | eps 1457 | win 1.00 | kill 100.0% | death   0.2% | ret   5.85 | ent 0.86\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it  990 |   8.3 min | steps  126720 | eps 1476 | win 1.00 | kill 100.0% | death   0.2% | ret   5.86 | ent 0.92\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it 1000 |   8.3 min | steps  128000 | eps 1504 | win 1.00 | kill 100.0% | death   0.2% | ret   5.85 | ent 0.70\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it 1010 |   8.4 min | steps  129280 | eps 1535 | win 1.00 | kill 100.0% | death   0.0% | ret   5.85 | ent 0.73\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it 1020 |   8.5 min | steps  130560 | eps 1564 | win 1.00 | kill 100.0% | death   0.2% | ret   5.85 | ent 0.83\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it 1030 |   8.6 min | steps  131840 | eps 1596 | win 1.00 | kill 100.0% | death   0.1% | ret   5.85 | ent 0.87\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it 1040 |   8.7 min | steps  133120 | eps 1627 | win 1.00 | kill 100.0% | death   0.1% | ret   5.85 | ent 0.66\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it 1050 |   8.8 min | steps  134400 | eps 1653 | win 1.00 | kill 100.0% | death   0.5% | ret   5.84 | ent 1.43\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it 1060 |   8.9 min | steps  135680 | eps 1686 | win 1.00 | kill 100.0% | death   0.1% | ret   5.85 | ent 0.70\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it 1070 |   9.0 min | steps  136960 | eps 1718 | win 1.00 | kill 100.0% | death   0.1% | ret   5.85 | ent 0.67\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it 1080 |   9.0 min | steps  138240 | eps 1749 | win 1.00 | kill 100.0% | death   0.0% | ret   5.85 | ent 0.84\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it 1090 |   9.1 min | steps  139520 | eps 1772 | win 1.00 | kill 100.0% | death   0.4% | ret   5.85 | ent 1.03\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it 1100 |   9.2 min | steps  140800 | eps 1798 | win 1.00 | kill 100.0% | death   0.1% | ret   5.85 | ent 0.72\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it 1110 |   9.3 min | steps  142080 | eps 1826 | win 1.00 | kill 100.0% | death   0.1% | ret   5.85 | ent 1.62\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it 1120 |   9.4 min | steps  143360 | eps 1839 | win 1.00 | kill  99.9% | death   0.2% | ret   5.81 | ent 0.64\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it 1130 |   9.5 min | steps  144640 | eps 1872 | win 1.00 | kill 100.0% | death   0.1% | ret   5.85 | ent 0.63\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it 1140 |   9.6 min | steps  145920 | eps 1904 | win 1.00 | kill 100.0% | death   0.4% | ret   5.85 | ent 0.62\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it 1150 |   9.6 min | steps  147200 | eps 1934 | win 1.00 | kill 100.0% | death   0.4% | ret   5.84 | ent 0.70\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it 1160 |   9.7 min | steps  148480 | eps 1967 | win 1.00 | kill 100.0% | death   0.5% | ret   5.85 | ent 0.77\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it 1170 |   9.8 min | steps  149760 | eps 2001 | win 1.00 | kill 100.0% | death   0.0% | ret   5.85 | ent 0.69\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it 1180 |   9.9 min | steps  151040 | eps 2027 | win 1.00 | kill 100.0% | death   0.4% | ret   5.85 | ent 1.30\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "[hard] it 1190 |  10.0 min | steps  152320 | eps 2058 | win 1.00 | kill 100.0% | death   0.1% | ret   5.85 | ent 0.66\n"
     ]
    },
    {
     "data": {
      "text/plain": [
       "'./outputs/ippo_hard.pt'"
      ]
     },
     "execution_count": 10,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "ac_hard, hist_hard, eps_hard = train_ippo(\"hard\")\n",
    "torch.save(ac_hard.state_dict(), f\"{OUT_DIR}/ippo_hard_ac.pt\")\n",
    "export_actor(ac_hard, f\"{OUT_DIR}/ippo_hard.pt\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 11,
   "id": "3f8330e5",
   "metadata": {
    "execution": {
     "iopub.execute_input": "2026-11-15T10:46:25.487103Z",
     "iopub.status.busy": "2026-11-15T10:46:25.486939Z",
     "iopub.status.idle": "2026-11-15T10:46:26.251269Z",
     "shell.execute_reply": "2026-11-15T10:46:26.250568Z"
    }
   },
   "outputs": [
    {
     "data": {
      "image/png": "iVBORw0KGgoAAAANSUhEUgAABv4AAAFyCAYAAAA9Jq0FAAAAOnRFWHRTb2Z0d2FyZQBNYXRwbG90bGliIHZlcnNpb24zLjEwLjksIGh0dHBzOi8vbWF0cGxvdGxpYi5vcmcvJkbTWQAAAAlwSFlzAAAPYQAAD2EBqD+naQABAABJREFUeJzs3Xd4FNX6B/DvzPb0XoAAIaB08AIiUkRF0YuFa0XRS7EDKnK9Kl4VQRDBK6JeBbFgA/vPriiiqAgiYAEFqaEFSCU92TJzfn/s7iSbbDZtk91kv5/n4clmdnb27CFwcuY973skIYQAEREREREREREREREREbVpcqAbQERERERERERERERERETNx8AfERERERERERERERERUTvAwB8RERERERERERERERFRO8DAHxEREREREREREREREVE7wMAfERERERERERERERERUTvAwB8RERERERERERERERFRO8DAHxEREREREREREREREVE7wMAfERERERERERERERERUTvAwB8RERERERERERERERFRO8DAHwWl0aNHY/To0YFuRqtavHgxevbsCVVVtWOSJOHhhx8OXKNChN1uR1paGp577rlAN4WIqF15+OGHIUkS8vLyfJ43efJkdO3a1eNYzTHwlVdegSRJOHjwoP8bSkRE1EjuMS4QDh48CEmS8N///jcg709EREREwY2BP6IG2rhxIx5++GEUFhb6/drFxcVYtGgR7r33Xshy6/yz/PzzzxsVVPz5558xbdo0DBo0CAaDod5J7ksvvYRevXrBbDajR48eeOaZZ5rZ4pZjMBgwa9YsLFiwAJWVlYFuDhERNcPOnTsxcuRIREZGYvDgwdi0aVOtc5YsWYI+ffrA4XAEoIVEREQN09g5W0MVFhZi4sSJiI2NRbdu3fDSSy/VOmfr1q0ICwtDZmam39+fiIiotaxevRpLly5ttfc7duwYHn74Yfz222+t9p5E3jDwR0Hpq6++wldffRXoZnjYuHEj5s6d2yKBv5dffhkOhwPXXHON369dl88//xxz585t1PkvvvgiJElCt27dfJ77/PPP48Ybb0SfPn3wzDPPYNiwYbjjjjuwaNGi5ja7xUyZMgV5eXlYvXp1oJtCRBRyXnjhBezevbvZ11EUBZdddhkURcHjjz+OpKQkXHrppSguLtbOycnJwbx58/Dkk09Cr9c3+z2JiIhaSmPnbA119913Y/369Zg7dy4uuugi3HTTTdi4caP2vBACd9xxB2bOnIn09HS/vz8REVFrCUTgb+7cuQz8UcAx8EdByWg0wmg0tuh7lJWVtej1G2PlypW45JJLYDabA92UOt12220oKirC1q1bcd5559V5XkVFBf7zn/9g3LhxeO+993DTTTfhtddew8SJE/HII4/g5MmTrdjqhouJicH555+PV155JdBNISIKOQaDASaTqdnX2bt3L3bv3o233noLt956K9577z2UlpZ6ZP3df//9GDVqFM4///xmvx8REVFb9Omnn2LhwoW444478PTTT2PUqFH45JNPtOdXrVqFQ4cO4f777w9gK4mIiAJPVdWgqA5WWVnpsT0UUX0Y+KMWs337dkiShI8//lg7tm3bNkiShL/97W8e51544YUYOnSo9n3NPf7Wr18PSZLwzjvvYMGCBejUqRPMZjPOPfdc7Nu3r962uPdf2LlzJ6699lrExsZixIgRWjsnT56Mbt26wWw2IyUlBVOnTkV+fr7H6//9738DANLT0yFJUq19ht544w0MGjQIFosFcXFxmDBhAo4cOVJv2zIzM7F9+3aMGTOm3nMPHTqEadOm4dRTT4XFYkF8fDyuvPLKWvsd2e12zJ07Fz169IDZbEZ8fDxGjBiBtWvXAnDupfTss88CgPZZ6ivdmZycDIvFUm8bv/32W+Tn52PatGkex6dPn46ysjJ89tln9V4jKysLU6dORXJyMkwmE/r06YOXX37Z4xz3z8Tbb7+N+++/HykpKQgPD8cll1xSq9/37t2Lyy+/HCkpKTCbzejUqRMmTJiAoqIij/POO+88bNiwAQUFBfW2kYiImubQoUPo3r07+vbti+zsbADe9/hrioqKCgBAbGwsACAsLAwWiwXl5eUAgF9++QWrVq3CkiVLmv1eREQUOjZs2IAhQ4bAbDYjIyMDzz//fJ3nNmRe+MMPP+DKK69E586dYTKZkJaWhrvuuksbx4CGz9lWrFiBjIwMmEwmDBkyBFu2bKn381RUVGhjJQDExcVpY2VZWRnuu+8+LFy4EBEREfVei4iIGsZ9b3LPnj247rrrEB0djcTERDz44IMQQuDIkSO49NJLERUVhZSUFDzxxBO1rmG1WjFnzhx0795dGz/uueceWK1Wj/NWrlyJc845B0lJSTCZTOjduzeWLVtW63pdu3bFRRddhA0bNuD000+H2WxGt27d8NprrzXoM/33v//FmWeeifj4eFgsFgwaNAjvvfderfMqKipwxx13ICEhAZGRkbjkkkuQlZVVa193oHH3BOu7Tzx69Gh89tlnOHTokDaO1jfvlCQJM2bMwKpVq9CnTx+YTCasWbOmQW1bv349hgwZAsBZWcz9nu4kg65du2Ly5Mm13rOu++BvvfUWHnjgAXTs2BFhYWEoLi7G5MmTERERgaysLIwfPx4RERFITEzE3XffDUVRfH42Ci2sb0Qtpm/fvoiJicH333+PSy65BIBzgiPLMn7//XcUFxcjKioKqqpi48aNuPnmm+u95mOPPQZZlnH33XejqKgIixcvxsSJE7F58+YGtenKK69Ejx498Oijj0IIAQBYu3YtDhw4gClTpiAlJQV//vknVqxYgT///BM//fQTJEnCZZddhj179uDNN9/Ek08+iYSEBABAYmIiAGDBggV48MEHcdVVV+HGG29Ebm4unnnmGYwaNQq//vorYmJi6myTu6RKzWCoN1u2bMHGjRsxYcIEdOrUCQcPHsSyZcswevRo7Ny5E2FhYQCcv0wsXLgQN954I04//XQUFxdj69at+OWXX3DeeefhlltuwbFjx7B27Vq8/vrrDeq7hvr1118BAIMHD/Y4PmjQIMiyjF9//RXXXXddna/Pzs7GGWecoQ20iYmJ+OKLL3DDDTeguLgYM2fO9Dh/wYIFkCQJ9957L3JycrB06VKMGTMGv/32GywWC2w2G8aOHQur1Yrbb78dKSkpyMrKwqefforCwkJER0d7tFEIgY0bN+Kiiy7yX6cQEREAYP/+/TjnnHMQFxeHtWvXauOpv5xyyimIjo7Gww8/jDvuuAPvvPMOiouLtTH2jjvuwIwZM9C9e3e/vi8REbVfO3bswPnnn4/ExEQ8/PDDcDgcmDNnDpKTk2ud29B54bvvvovy8nLcdtttiI+Px88//4xnnnkGR48exbvvvgsADZqzrV69GiUlJbjlllsgSRIWL16Myy67DAcOHIDBYKjzMw0ZMgRLlixBz549ceDAAaxZswYvvPACAODRRx9Fx44dcf311zez54iIyJurr74avXr1wmOPPYbPPvsM8+fPR1xcHJ5//nmcc845WLRoEVatWoW7774bQ4YMwahRowA4M88uueQSbNiwATfffDN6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jB49GoMGDUJcXBy2bt2K9957DzNmzKj1ee644w6MHTsWOp0OEyZMqPO9Dx06hNdffx1AVZDSnS3XpUsXXH/99QCcaeiPPPIIpk+fjiuvvBJjx47FDz/8gDfeeAMLFiyody/Hxx57DN9++y2GDh2Km266Cb1790ZBQQF++eUXfP311ygoKPA4Py4uDiNGjMCUKVOQnZ2NpUuXonv37rjpppsAOPeqmDFjBq688kqccsopcDgceP3117VBu7q1a9di+PDhtfqTiIiaT5ZlvPHGGxg/fjyuuuoqfP7551q5zZagKApmzpyJf//73x4rXa+44grcc889SExMxKFDh7Bjxw6sWrWqxdpBRERt29y5c7FmzRqMHDkS06ZNg8PhwDPPPIM+ffpg+/bt2nkNnRf27NkTGRkZuPvuu5GVlYWoqCi8//77XvflaeycrSkefPBB9OvXD1deeaV27PLLL8e8efNw2223oUuXLnj++efrLC1HRESt4/rrr8c777yDW2+9Fd9++y2GDx8ORVHw119/4Z133sGXX36JwYMH4/zzz4fRaMTFF1+MW265BaWlpXjhhReQlJSE48eP+60948aNw5IlS3DBBRfg2muvRU5ODp599ll0797dY3wcNGgQLr/8cixduhT5+fk444wz8N1332HPnj0APDPkGntPsCEGDRqEt99+G7NmzcKQIUMQERGBiy++uNHXaWjbMjIyEBMTg+XLlyMyMhLh4eEYOnQo0tPTceONN+K9997DBRdcgKuuugr79+/HG2+8gYyMjEa3h6hegqiFFRcXC51OJyIjI4XD4dCOv/HGGwKAuP7662u95qyzzhJnnXWW9v23334rAIh3333X47zMzEwBQKxcudJnG+bMmSMAiNzc3FrPHT16VPzjH/8QMTExIjo6Wlx55ZXi2LFjAoCYM2eOx7mPPPKI6Nixo5BlWQAQmZmZ2nPvv/++GDFihAgPDxfh4eGiZ8+eYvr06WL37t0+2yaEEEuWLBERERGivLzc43jNNpw8eVJMmTJFJCQkiIiICDF27Fjx119/iS5duohJkyZp582fP1+cfvrpIiYmRlgsFtGzZ0+xYMECYbPZtHMcDoe4/fbbRWJiopAkSdT334H778Dbn+p/V24rVqwQp556qjAajSIjI0M8+eSTQlXVevtCCCGys7PF9OnTRVpamjAYDCIlJUWce+65YsWKFbXa8+abb4rZs2eLpKQkYbFYxLhx48ShQ4e08w4cOCCmTp0qMjIyhNlsFnFxceLss88WX3/9tcd7FhYWCqPRKF588cUGtZGIiOrnbfwtLy8XZ511loiIiBA//fSTEEKISZMmiS5duni8tuYYuHLlylpjry/PPvus6NSpkygrK/M4brfbxaxZs0RCQoLo0qWLePXVV5v02YiIKHR89913YtCgQcJoNIpu3bqJ5cuXa2NcTQ2ZF+7cuVOMGTNGREREiISEBHHTTTeJ33//vdbctq45m3se/Pjjj9d6f2/z2Lps375dGI1G8euvv9Z67pVXXhFdu3YV8fHxYtasWR5zeSIiary67k1OmjRJhIeH1zr/rLPOEn369PE4ZrPZxKJFi0SfPn2EyWQSsbGxYtCgQWLu3LmiqKhIO+/jjz8W/fv3F2azWXTt2lUsWrRIvPzyy7XmU126dBHjxo3z+t7e7vXV9NJLL4kePXoIk8kkevbsKVauXOl1fCwrKxPTp08XcXFxIiIiQowfP17s3r1bABCPPfaYx7mNuSfYkPvEpaWl4tprrxUxMTECQK15Z00AxPTp070+15C2CSHERx99JHr37i30en2t9jzxxBOiY8eOwmQyieHDh4utW7c2+D64EHX/vNT1ewmFLkmIZu52SUTNVlRUhG7dumHx4sW44YYbAt2cNmH9+vU4++yz8e677+KKK65o9vWWLl2KxYsXY//+/XVunktERERERERERETN89tvv+G0007DG2+8gYkTJwa6OUTtDvf4IwoC0dHRuOeee/D4449DVdVANyfk2O12LFmyBA888ACDfkRERERERERERH5SUVFR69jSpUshyzJGjRoVgBYRtX/c448oSNx777249957A92MkGQwGHD48OFAN4OIiIiIiIiIiKhdWbx4MbZt24azzz4ber0eX3zxBb744gvcfPPNSEtLC3TziNolBv6IiIiIiIiIiIiIiMjvzjzzTKxduxaPPPIISktL0blzZzz88MP4z3/+E+imEbVb3OOPiIiIiIiIiIiIiIiIqB3gHn9ERERERERERERERERE7QADf0RERERERERERERERETtQJvY409VVRw7dgyRkZGQJCnQzSEioiAlhEBJSQk6dOgAWW7ba1s49hERUUNw7CMiolDE8Y+IiEJNY8a+NhH4O3bsGNLS0gLdDCIiaiOOHDmCTp06BboZzcKxj4iIGoNjHxERhSKOf0REFGoaMva1icBfZGQkAOcHioqKavTrVVVFbm4uEhMT2/wqoJbCPvKN/eMb+8c39k/9/NVHxcXFSEtL08aNtqy5Yx/An736sH98Y//Uj33kG/vHN459tXHsa3nsn/qxj3xj//jG/vHNn/3D8a8Kf+7qxz7yjf3jG/vHN/ZP/QIx92sTgT93mntUVFSTB8DKykpERUXxh68O7CPf2D++sX98Y//Uz9991B7KozR37AP4s1cf9o9v7J/6sY98Y//4xrGvNo59LY/9Uz/2kW/sH9/YP761RP9w/OPPXUOwj3xj//jG/vGN/VO/QMz9+DdBRERERERERERERERE1A4w8EdERERERERERERERETUDjDwR0RERERERERERNQEWVlZuO666xAfHw+LxYJ+/fph69atgW4WERGFsDaxxx8REREREREREVFboigK7HZ7oJsRNFRVhd1uR2VlZb17HBkMBuh0ulZqWdOdPHkSw4cPx9lnn40vvvgCiYmJ2Lt3L2JjYwPdNCIiCmEM/BEREREREREREfmJEALHjx9HYWFhoJsSVIQQUFUVJSUlkCSp3vNjYmKQkpLSoHMDZdGiRUhLS8PKlSu1Y+np6QFsEREREQN/REREREREREREfpOdnY2ioiIkJSUhLCwsqANXrUkIAYfDAb1e77NPhBAoLy9HTk4OACA1NbW1mthoH3/8McaOHYsrr7wS3333HTp27Ihp06bhpptuqvM1VqsVVqtV+764uBiAMyNSVdVGt0FVVS2oSt6xj3xj//jG/vGN/VM/f/VRY17f6MDf999/j8cffxzbtm3D8ePH8cEHH2D8+PE+X7N+/XrMmjULf/75J9LS0vDAAw9g8uTJjX1rIiKiVlHfWCeEwJw5c/DCCy+gsLAQw4cPx7Jly9CjRw/tnIKCAtx+++345JNPIMsyLr/8cjz11FOIiIgIwCciIiIiIqLWoKoqCgsLkZycjPj4+EA3J6g0NPAHABaLBQCQk5ODpKSkoC37eeDAASxbtgyzZs3C/fffjy1btuCOO+6A0WjEpEmTvL5m4cKFmDt3bq3jubm5qKysbHQbVFVFUVERhBD1llANVewj39g/vrF/fGP/1M9ffVRSUtLgcxsd+CsrK8OAAQMwdepUXHbZZfWen5mZiXHjxuHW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/H+dn5/PvHnz9P91HSn21UzxLzrFv+gU+6JT7Ksbxb/6o/gXnWJfdIp90Sn21Uzxr/YU++qPYl90in3RKfbVTPEvOsW+2otF7GvxrT7Hjx/P+eefz7BhwxgxYgRPPPEERUVFXHjhhbEeWsxdeeWVvP3223z66aekpqaG+smmp6eTlJQU49HFXmpqaqW+3ykpKbRt21b9wAOuu+46Ro8ezf3338/pp5/O/PnzefHFF3nxxRdjPbQm4YQTTuC+++6jW7duHHDAAfz000889thjXHTRRbEeWkwUFhayatWq0PM1a9awePFi2rRpQ7du3bj22mu599576dOnDz179uS2226jU6dOnHTSSbEbdDOl2Bed4l90in/RKfZFp9hXmeJf41H8q55iX3SKfdEp9tVM8S+SYl/jUeyrnmJfdIp9NVP8i06xL1KTi31WHHj66aetbt26WR6PxxoxYoT1ww8/xHpITQJQ5Z/JkyfHemhN1uGHH25dc801sR5Gk/K///3P6t+/v5WQkGD17dvXevHFF2M9pCYjPz/fuuaaa6xu3bpZiYmJVq9evaxbb73VKisri/XQYuKbb76p8v+c888/37IsyzJN07rtttusrKwsKyEhwfrTn/5krVixIraDbsYU+6qn+Fd3in+RFPuqp9hXmeJf41L8q5piX90p9kVS7ItO8S+SYl/jUuyrmmJf3Sn2Vab4Vz3FvkhNLfYZlmVZDZNSFBEREREREREREREREZHG0qLX+BMRERERERERERERERGJF0r8iYiIiIiIiIiIiIiIiLQASvyJiIiIiIiIiIiIiIiItABK/ImIiIiIiIiIiIiIiIi0AEr8iYiIiIiIiIiIiIiIiLQASvyJiIiIiIiIiIiIiIiItABK/ImIiIiIiIiIiIiIiIi0AEr8iYiIiIiIiIiIiIiIiLQASvyJxNjMmTMxDIPc3NxYD0VERKRRKPaJiEg8UvwTEZF4o9gnEhtK/InE2OjRo9myZQvp6en1+r49evTgiSeeqNf3FBERqQ+KfSIiEo8U/0REJN4o9onEhivWAxCJdx6Phw4dOsR6GCIiIo1GsU9EROKR4p+IiMQbxT6R2FDFn0g9O+KII7jqqqu49tprad26NVlZWbz00ksUFRVx4YUXkpqayj777MOXX34JVC55f/XVV8nIyOCrr75i//33p1WrVhx77LFs2bIl4jOuvfbaiM896aSTuOCCC0Kvr1u3juuuuw7DMDAMI7Tf7NmzOfTQQ0lKSqJr165cffXVFBUVhV5/9tln6dOnD4mJiWRlZfG3v/2tYSZKRERaDMU+ERGJR4p/IiISbxT7RJoHJf5EGsBrr71Gu3btmD9/PldddRX/+Mc/OO200xg9ejSLFi3imGOO4dxzz6W4uLjK44uLi3nkkUd44403mDVrFuvXr+eGG26o9ed/9NFHdOnShbvvvpstW7aEgufq1as59thjOfXUU/n555957733mD17NuPGjQPgxx9/5Oqrr+buu+9mxYoVTJkyhcMOO2zvJ0RERFo8xT4REYlHin8iIhJvFPtEmj4l/kQawKBBg/jXv/5Fnz59mDBhAomJibRr145LL72UPn36cPvtt7Njxw5+/vnnKo/3er08//zzDBs2jCFDhjBu3DimT59e689v06YNTqeT1NRUOnToECqpnzhxImeffTbXXnstffr0YfTo0Tz11FO8/vrrlJaWsn79elJSUjj++OPp3r07gwcP5uqrr66XORERkZZNsU9EROKR4p+IiMQbxT6Rpk9r/Ik0gIEDB4YeO51O2rZty4ABA0LbsrKyAMjJySEtLa3S8cnJyfTu3Tv0vGPHjuTk5Oz1uJYsWcLPP//MW2+9FdpmWRamabJmzRqOPvpounfvTq9evTj22GM59thjOfnkk0lOTt7rzxYRkZZNsU9EROKR4p+IiMQbxT6Rpk8VfyINwO12Rzw3DCNiW7D3tGmatT7esqzQc4fDEfEc7LtlalJYWMhll13G4sWLQ3+WLFnC77//Tu/evUlNTWXRokW88847dOzYkdtvv51BgwaF+nCLiIhUR7FPRETikeKfiIjEG8U+kaZPiT+RZigzMzNi0Vu/38/SpUsj9vF4PPj9/ohtQ4YM4bfffmOfffap9Mfj8QDgcrkYM2YMDz30ED///DNr165lxowZDf9NiYiIRKHYJyIi8UjxT0RE4o1in8jeU+JPpBk66qij+Pzzz/n8889Zvnw5//jHPyrdndKjRw9mzZrFpk2b2L59OwA33XQTc+bMYdy4cSxevJjff/+dTz/9NLTI7WeffcZTTz3F4sWLWbduHa+//jqmabLffvs19rcoIiISQbFPRETikeKfiIjEG8U+kb2nNf5EmqGLLrqIJUuWcN555+Fyubjuuus48sgjI/a5++67ueyyy+jduzdlZWVYlsXAgQP59ttvufXWWzn00EOxLIvevXtzxhlnAJCRkcFHH33EnXfeSWlpKX369OGdd97hgAMOiMW3KSIiEqLYJyIi8UjxT0RE4o1in8jeM6zdG+aKiIiIiIiIiIiIiIiISLOjVp8iIiIiIiIiIiIiIiIiLYASfyIiIiIiIiIiIiIiIiItgBJ/IiIiIiIiIiIiIiIiIi2AEn8iIiIiIiIiIiIiIiIiLYASfyIiIiIiIiIiIiIiIiItgBJ/IiIiIiIiIiIiIiIiIi2AEn8iIiIiIiIiIiIiIiIiLYASfyIiIiIiIiIiIiIiIiItgBJ/IiIiIiIiIiIiIiIiIi2AEn8iIiIiIiIiIiIiIiIiLYASfyIiIiIiIiIiIiIiIiItgBJ/IiIiIiIiIiIiIiIiIi3A/wOAg3UUDbwE6gAAAABJRU5ErkJggg==",
      "text/plain": [
       "<Figure size 1800x380 with 4 Axes>"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    }
   ],
   "source": [
    "fig, axes = plt.subplots(1, 4, figsize=(18, 3.8))\n",
    "for name, hist in [(\"easy\", hist_easy), (\"hard\", hist_hard)]:\n",
    "    mins = [h[\"minutes\"] for h in hist]\n",
    "    for ax, key, title in zip(axes, [\"win\", \"kill_pct\", \"death_pct\", \"ret\"],\n",
    "                              [\"win rate (last 10 eps)\", \"kill %\", \"death %\", \"mean agent return\"]):\n",
    "        ax.plot(mins, [h[key] for h in hist], label=name); ax.set_title(title); ax.set_xlabel(\"minutes\")\n",
    "for ax in axes: ax.grid(alpha=.3); ax.legend()\n",
    "plt.tight_layout(); plt.savefig(f\"{OUT_DIR}/training_curves.png\", dpi=120); plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "4e175bdb",
   "metadata": {},
   "source": [
    "## 8. Score against the random policy\n",
    "\n",
    "Policies are loaded back from the exported TorchScript files, exactly as they will be in\n",
    "Subtask B."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 12,
   "id": "7d4a7c78",
   "metadata": {
    "execution": {
     "iopub.execute_input": "2026-11-15T10:46:26.252973Z",
     "iopub.status.busy": "2026-11-15T10:46:26.252814Z",
     "iopub.status.idle": "2026-11-15T10:46:36.201434Z",
     "shell.execute_reply": "2026-11-15T10:46:36.200708Z"
    }
   },
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "easy/ippo_easy               [easy] win 100.0% | draw   0.0% | loss   0.0% | kill  99.9% | death   0.6% | K/D 161.90 | len 82\n",
      "hard/ippo_hard               [hard] win 100.0% | draw   0.0% | loss   0.0% | kill  99.9% | death   0.2% | K/D 404.50 | len 82\n",
      "hard/ippo_easy (transfer)    [hard] win 100.0% | draw   0.0% | loss   0.0% | kill 100.0% | death   0.5% | K/D 202.50 | len 79\n"
     ]
    }
   ],
   "source": [
    "pol_easy = load_policy(f\"{OUT_DIR}/ippo_easy.pt\")\n",
    "pol_hard = load_policy(f\"{OUT_DIR}/ippo_hard.pt\")\n",
    "results = {\n",
    "    \"easy/ippo_easy\": evaluate(pol_easy, RandomPolicy(seed=7), \"easy\"),\n",
    "    \"hard/ippo_hard\": evaluate(pol_hard, RandomPolicy(seed=7), \"hard\"),\n",
    "    \"hard/ippo_easy (transfer)\": evaluate(pol_easy, RandomPolicy(seed=7), \"hard\"),\n",
    "}\n",
    "for k, r in results.items():\n",
    "    print(f\"{k:28s}\", fmt(r))\n",
    "with open(f\"{OUT_DIR}/results.json\", \"w\") as f:\n",
    "    json.dump({k: {kk: (float(vv) if not isinstance(vv, str) else vv) for kk, vv in r.items()}\n",
    "               for k, r in results.items()}, f, indent=2)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 13,
   "id": "2afac991",
   "metadata": {
    "execution": {
     "iopub.execute_input": "2026-11-15T10:46:36.203239Z",
     "iopub.status.busy": "2026-11-15T10:46:36.203062Z",
     "iopub.status.idle": "2026-11-15T10:46:36.431182Z",
     "shell.execute_reply": "2026-11-15T10:46:36.430503Z"
    }
   },
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "{'red_alive': 81, 'blue_alive': 0, 'red_kills': 81, 'red_deaths': 0, 'blue_kills': 0, 'blue_deaths': 81, 'n_red': 81, 'n_blue': 81, 'frames': 33, 'winner': 'red'}\n"
     ]
    },
    {
     "data": {
      "image/gif": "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",
      "text/plain": [
       "<IPython.core.display.Image object>"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    }
   ],
   "source": [
    "# replay of one evaluation episode in the hard setting (red = IPPO, blue = random)\n",
    "stats, frames = run_episode(bz.parallel_env(\"hard\"), pol_hard, RandomPolicy(seed=7), EVAL_SEED, record=True)\n",
    "print(stats)\n",
    "gif = bz.save_gif(frames[::2], f\"{OUT_DIR}/replay_hard.gif\", fps=10)\n",
    "display(Image(filename=gif))"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "d7781182",
   "metadata": {},
   "source": [
    "## 9. Subtask B — playing against the baselines\n",
    "\n",
    "The baselines are TorchScript files with the interface above (`obs (N,13,13,7) -> logits (N,21)`).\n",
    "Your agents play **red**, the baseline plays **blue** (it sees mirrored observations, exactly\n",
    "like your agents do).\n",
    "\n",
    "```python\n",
    "baseline = load_policy(\"/kaggle/input/battle-zones-baselines/baseline_1.pt\")\n",
    "my_policy = load_policy(f\"{OUT_DIR}/my_policy.pt\")      # or any object with .act(obs)\n",
    "print(fmt(evaluate(my_policy, baseline, \"hard\", n_episodes=50)))\n",
    "```\n",
    "\n",
    "**What to submit** (see the task description): the two notebooks of Subtask A\n",
    "(one value-based, one policy-based method, both evaluated in the easy and the hard setting),\n",
    "the exported policies, `results.json`, and the report."
   ]
  }
 ],
 "metadata": {
  "kaggle": {
   "accelerator": "gpu",
   "isInternetEnabled": true
  },
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.10.22"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
