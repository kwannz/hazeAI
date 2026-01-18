# Bitget API 配置指南

本文档指导您如何注册 Bitget 测试网账户、获取 API 凭证并配置 Haze 交易系统。

---

## 📋 前置准备

1. **电子邮件地址**：用于注册测试网账户
2. **终端访问**：用于设置环境变量
3. **Haze 项目**：已完成环境配置（虚拟环境已创建）

---

## 🔧 第一步：注册 Bitget 测试网账户

### 1.1 访问 Bitget 测试网

> **测试网地址**: https://testnet.bitget.com （或访问 Bitget 官网查找测试网入口）

### 1.2 创建测试账户

1. 点击 **"注册"** 或 **"Sign Up"**
2. 填写电子邮件地址和密码
3. 完成邮箱验证
4. 登录测试网账户

### 1.3 获取测试资金

- 测试网通常提供免费的测试USDT
- 在账户管理中找到 **"领取测试币"** 或 **"Faucet"**
- 申请 10,000 - 50,000 USDT 测试资金

---

## 🔑 第二步：创建 API 密钥

### 2.1 进入 API 管理

1. 登录测试网账户
2. 进入 **"账户设置"** → **"API 管理"**
3. 点击 **"创建 API"** 或 **"Create API Key"**

### 2.2 配置 API 权限

**重要配置项**：

| 配置项 | 设置值 | 说明 |
|--------|--------|------|
| API 名称 | `haze_testnet_api` | 便于识别 |
| 权限 | **读取 + 交易** | 允许查看账户和执行交易 |
| IP 白名单 | `留空` 或 `你的公网IP` | 测试网可留空 |
| Passphrase | **自定义密码** | 请妥善保存 |

**示例权限设置**：
- ✅ **读取权限**（Read）：查看账户余额、持仓、订单
- ✅ **交易权限**（Trade）：下单、撤单
- ❌ **提币权限**（Withdraw）：测试网不需要

### 2.3 保存 API 凭证

创建成功后，系统会显示：

```
API Key:      xxxxxxxxxxxxxxxxxxxxxxxx
API Secret:   yyyyyyyyyyyyyyyyyyyyyyyy
Passphrase:   your_custom_passphrase
```

⚠️ **安全提示**：
- **立即复制并保存**，关闭后将无法再次查看 `API Secret`
- 不要将凭证提交到 Git 仓库
- 使用环境变量存储凭证

---

## 🌐 第三步：配置 Haze 环境变量

### 3.1 创建环境变量文件（推荐）

在项目根目录创建 `.env` 文件：

```bash
cd /Users/zhaoleon/Downloads/hazetrade
touch .env
```

编辑 `.env` 文件，添加以下内容：

```bash
# Bitget 测试网 API 凭证
BITGET_TESTNET_API_KEY="你的 API Key"
BITGET_TESTNET_API_SECRET="你的 API Secret"
BITGET_TESTNET_API_PASSWORD="你的 Passphrase"

# 可选：其他环境变量
TELEGRAM_TOKEN="telegram_bot_token"
TELEGRAM_CHAT_ID="telegram_chat_id"
JWT_SECRET_KEY="your_jwt_secret"
API_USERNAME="admin"
API_PASSWORD="your_admin_password"
```

**示例**：

```bash
BITGET_TESTNET_API_KEY="bg_1a2b3c4d5e6f7g8h9i0j"
BITGET_TESTNET_API_SECRET="abcdefghijklmnopqrstuvwxyz1234567890"
BITGET_TESTNET_API_PASSWORD="MySecurePass123!"
```

### 3.2 加载环境变量

在运行 Haze 前，需要加载环境变量：

```bash
# 方法1: 使用 export（临时）
export $(cat .env | xargs)

# 方法2: 使用 source（推荐）
source .env

# 方法3: 在 shell 配置中永久设置
echo "source /Users/zhaoleon/Downloads/hazetrade/.env" >> ~/.zshrc
source ~/.zshrc
```

### 3.3 验证环境变量

```bash
echo $BITGET_TESTNET_API_KEY
# 应输出: bg_1a2b3c4d5e6f7g8h9i0j

echo $BITGET_TESTNET_API_SECRET
# 应输出: abcdefg... (完整密钥)
```

---

## ✅ 第四步：测试 API 连接

### 4.1 激活虚拟环境

```bash
cd /Users/zhaoleon/Downloads/hazetrade
source .venv/bin/activate
```

### 4.2 加载环境变量

```bash
source .env
```

### 4.3 测试连接

使用 Freqtrade 的 `test-pairlist` 命令测试：

```bash
freqtrade test-pairlist -c haze/config/config.bitget.testnet.json
```

**预期输出**：

```
2026-01-17 18:00:00 - freqtrade.configuration - INFO - Using config: haze/config/config.bitget.testnet.json
2026-01-17 18:00:00 - freqtrade.exchange.exchange - INFO - Instance is running with dry_run: False
2026-01-17 18:00:00 - freqtrade.exchange.bitget - INFO - Using Exchange "Bitget" (testnet)
Pairs available in exchange: BTC/USDT:USDT, ETH/USDT:USDT, SOL/USDT:USDT
```

**如果失败**，可能的错误：

| 错误信息 | 原因 | 解决方法 |
|----------|------|----------|
| `Authentication failed` | API凭证错误 | 检查 `.env` 中的凭证是否正确 |
| `Invalid API key` | API Key 格式错误 | 重新创建 API Key |
| `Permission denied` | API权限不足 | 确保勾选了"交易权限" |
| `Sandbox mode not enabled` | 测试网未启用 | 检查配置文件中 `"sandbox": true` |

---

## 🔒 安全最佳实践

### 1. 不要硬编码凭证

❌ **错误做法**：

```json
{
  "exchange": {
    "key": "bg_1a2b3c4d5e6f7g8h9i0j",
    "secret": "abcdefg...",
    "password": "MyPass123"
  }
}
```

✅ **正确做法**：

```json
{
  "exchange": {
    "key": "${BITGET_TESTNET_API_KEY}",
    "secret": "${BITGET_TESTNET_API_SECRET}",
    "password": "${BITGET_TESTNET_API_PASSWORD}"
  }
}
```

### 2. 添加 `.env` 到 `.gitignore`

确保 `.gitignore` 包含：

```
.env
*.env
config.*.local.json
```

### 3. 定期轮换 API 密钥

- 每 3-6 个月更新一次 API 密钥
- 测试网密钥可根据需要更新

### 4. 限制 API 权限

- 测试阶段：只启用 **读取 + 交易** 权限
- 实盘阶段：考虑使用只读 API 进行监控

---

## 📊 第五步：下一步操作

API 配置完成后，您可以继续：

### 5.1 下载历史数据

```bash
freqtrade download-data \
  -p BTC/USDT:USDT ETH/USDT:USDT SOL/USDT:USDT \
  -t 5m --timerange 20240801-20250115 \
  -c haze/config/config.bitget.testnet.json
```

### 5.2 运行回测

```bash
freqtrade backtesting \
  --strategy HazeStrategy \
  -c haze/config/config.haze.json \
  --timerange 20241001-20250115
```

### 5.3 启动 Dry-run 模拟交易

```bash
freqtrade trade \
  --strategy HazeStrategy \
  -c haze/config/config.bitget.testnet.json \
  --dry-run
```

---

## 🆘 常见问题

### Q1: 如何验证 API 是否工作？

**A**: 使用 `ccxt` 库测试：

```python
import ccxt
import os

exchange = ccxt.bitget({
    'apiKey': os.getenv('BITGET_TESTNET_API_KEY'),
    'secret': os.getenv('BITGET_TESTNET_API_SECRET'),
    'password': os.getenv('BITGET_TESTNET_API_PASSWORD'),
    'options': {'defaultType': 'swap', 'sandboxMode': True}
})

balance = exchange.fetch_balance()
print(f"USDT余额: {balance['USDT']['total']}")
```

### Q2: 测试网和主网有什么区别？

| 特性 | 测试网 | 主网 |
|------|--------|------|
| 资金 | 虚拟资金，无实际价值 | 真实资金 |
| 风险 | 无财务风险 | 有财务风险 |
| 数据 | 测试数据，可能不完整 | 真实市场数据 |
| 用途 | 策略开发、测试 | 实盘交易 |
| API 端点 | `https://api-testnet.bitget.com` | `https://api.bitget.com` |

### Q3: 如果忘记 Passphrase 怎么办?

**A**:
1. 删除旧的 API Key
2. 重新创建新的 API Key
3. 更新 `.env` 文件中的凭证

### Q4: 可以在多个项目中使用同一个 API Key 吗？

**A**: 可以，但不推荐。建议为每个项目创建独立的 API Key，便于管理和撤销。

---

## 📚 相关资源

- **Bitget API 文档**: https://bitgetlimited.github.io/apidoc/en/mix/
- **CCXT 文档**: https://docs.ccxt.com/
- **Freqtrade 文档**: https://www.freqtrade.io/en/stable/

---

**配置完成后，请返回主文档继续实施计划！** 🚀

**下一步**: [下载历史数据并运行回测](./QUICKSTART.md)
