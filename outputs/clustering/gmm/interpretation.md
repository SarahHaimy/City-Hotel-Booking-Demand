# Interpretation of the tuned Gaussian mixture model

The model grouped 53,053 bookings by lead time, length of stay, approximate party size, special requests, presence of children, parking requests and repeat-guest status. It used two spherical components and ten initializations.

**Cluster 0 — Shorter stays booked closer to arrival.** These 12,619 bookings (23.79%) were made 14.6 days before arrival on average. They averaged 1.69 nights and 1.49 guests. Repeat guests accounted for 11.0% of bookings, compared with 0.4% in the other group.

**Cluster 1 — Longer stays booked further ahead.** These 40,434 bookings (76.21%) were made 97.8 days in advance on average. They averaged 3.61 nights and 2.19 guests. Children or babies were present in 11.9% of bookings, compared with 3.3% in Cluster 0.

The average daily rate was €101.14 in Cluster 0 and €114.90 in Cluster 1. The model did not use price to assign bookings. This difference is descriptive and does not establish that booking earlier causes a higher rate.

The plot displays the first two principal components (62.36% of the variance). GMM used all 4 retained components (97.09%). The groups overlap, so these profiles describe average tendencies. The records represent bookings and cannot establish individual travel motives. Party size counts the presence of babies as one additional guest.
