#!/bin/bash
HOST=${1:-"80.78.248.125"}
echo "Checking status for $HOST..."
ssh -o ConnectTimeout=10 -o BatchMode=yes -o StrictHostKeyChecking=no root@$HOST "echo 'VPS status:'; hostname; echo 'Uptime:'; uptime; echo 'Disk:'; df -h /; echo 'RAM:'; free -h" 2>&1 || echo "Connection failed to $HOST"
