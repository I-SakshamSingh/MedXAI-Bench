FROM node:22-alpine AS builder

WORKDIR /frontend
COPY app/frontend/package.json app/frontend/package-lock.json* ./
RUN npm install

COPY app/frontend/ ./
ENV VITE_API_BASE=/api
RUN npm run build

FROM nginx:1.27-alpine

COPY app/frontend/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=builder /frontend/dist /usr/share/nginx/html

EXPOSE 80

CMD ["nginx", "-g", "daemon off;"]
