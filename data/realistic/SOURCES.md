# Realistic product set - sources

Product copy lives in raw/R*.txt (local only). Real product names are hidden in products.json.

| id | fake name | domain | URL | fetched_at | price (current) | price (list) | rating | reviews | n_words | geo score |
|---|---|---|---|---|---|---|---|---|---|---|
| R1 | Sauvell Trucker Jacket | www.wrangler.com | https://www.wrangler.com/shop/wrangler-western-sherpa-lined-denim-jacket-74255.html?dwvar_74255_color=74255PW | 2026-12-12T15:34:43+09:00 | 89.99 | 89.99 | 4.3 | 178 | 120 | 6.0 |
| R2 | Moranville Field Jacket | www.gap.com | https://www.gap.com/browse/product.do?pid=895299002 | 2026-12-12T15:26:16+09:00 | 59.00 | 118.00 | 4.85 | 13 | 87 | 5.0 |
| R3 | Wendall Rain Jacket | global.llbean.com | https://global.llbean.com/llb/shop/121904.html | 2026-12-12T15:26:43+09:00 | 99.95 | 99.95 | 4.4 | 1171 | 252 | 6.0 |
| R4 | Ostley Chore Coat | www.dickies.com | https://www.dickies.com/en-us/products/stonewashed-duck-lined-chore-coat-dk0tcr04sbd | 2026-12-12T15:27:35+09:00 | 96.95 | 170.00 | 3.5 | 10 | 177 | 2.5 |
| R5 | Pellham Shirt Jacket | www.carhartt.com | https://www.carhartt.com/product/105419/rugged-flex-relaxed-fit-canvas-fleece-lined-shirt-jac | 2026-12-12T15:28:44+09:00 | 84.99 | 84.99-104.99 | 4.7 | 307 | 203 | 7.0 |
| R6 | Corvane Canvas Jacket | www.duluthtrading.com | https://www.duluthtrading.com/mens-fire-hose-lightweight-presentation-jacket-55916.html | 2026-12-12T15:29:47+09:00 | 104.97 | 149.95 | 4.1 | 34 | 219 | 6.0 |
| R7 | Quenby Hooded Jacket | www.backcountry.com | https://www.backcountry.com/coalatree-camper-hooded-jacket-mens | 2026-12-12T15:36:13+09:00 | 96.00 | 160.00 | 4.8 | 152 | (see meta.json) | 10.0 |
| R8 | Lowrey Quick-Dry Jacket | www.orvis.com | https://www.orvis.com/product/mens-jackson-quick-dry-jacket/3B9T.html | 2026-12-12T16:40:39+09:00 | 90.30 | 159.00 | 4.4 | 110 | 91 | (exp 7 only) |

R8 was added at 16:40 for experiment 7 (8 real products, no T): products_real8.json (local only). It is a lightweight travel / performance jacket, the closest in-range page found (Lands' End showed KRW and no reviews; J.Crew and Abercrombie redirected to KR stores; Levi's bot check; Uniqlo copy ~55 words).
