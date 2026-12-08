LOCAL_DEV_IMAGE ?= stt-api:local-dev

.PHONY: check lint test local-dev-image

check: lint test

lint:
	docker run --rm $(LOCAL_DEV_IMAGE) sh -ec 'ruff check . && ruff format --check .'

test:
	docker run --rm $(LOCAL_DEV_IMAGE) pytest

local-dev-image:
	docker build --target local-dev -f app/Dockerfile -t $(LOCAL_DEV_IMAGE) .
