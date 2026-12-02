INFORMATION
| File | Columns and meaning|
|----------|----------|
| `orders.csv` (raw, deliberately dirty)     | `order\_id` identifier; `customer\_id` joins to `customers.csv`; `restaurant\_id` joins to `restaurants.csv`; `order\_ts` order time, stored as text in two formats (`YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM`); `city` with inconsistent case, stray spaces and the spelling "Bangalore"; `items` number of items; `order\_value\_inr` basket value in Indian Rupees, some rows stored as text such as `INR 1,240`; `distance\_km` restaurant-to-customer distance; `prep\_time\_min` kitchen preparation time; `rider\_load` orders already assigned to the rider; `weather` (`clear`, `rain`, `heavy\_rain`, or the text `NA`); `payment\_mode`; `promo\_used` (0/1); `delivery\_time\_min` target of Part B, Stage 1 (ETA); `cancelled` (0/1) target of Part B, Stage 2 (cancellation risk); `refund\_issued` (0/1) recorded after the order outcome.    |
|`restaurants.csv`|`restaurant\_id`, `cuisine`, `rating`, `avg\_prep\_min`, `price\_tier` (1 to 3).|
|`customers.csv`|`customer\_id`, `city`, `monthly\_orders`, `avg\_order\_value\_inr`, `promo\_share`, `late\_night\_share` (three hidden behavioural segments; used in Part C).|
|`interactions.csv`|`user\_id`, `restaurant\_id`, `rating` (1 to 5). A separate rating panel: `user\_id` is not the `customer\_id` of `customers.csv`.|
|`tickets.csv`|`ticket\_id`, `text`, `category` (`delivery\_delay`, `refund`, `wrong\_item`, `payment\_failure`, `food\_quality`, `account`).|
|`help\_center.json`, `golden\_set.json`|18 policy documents (`doc\_id`, `text`) and 16 questions with the `expected\_doc\_id` that answers each.|
|`anomaly\_truth.csv`|`order\_id` of the 120 orders into which an abnormal basket (25 to 39 items, INR 14,000 to 40,000) was injected. Use it only to score anomaly detectors in Part C.|
	
	
	
	
	
	
	
